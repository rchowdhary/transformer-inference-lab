"""Proposed focused regressions; execute only in an approved test workspace."""
from pathlib import Path
from unittest.mock import Mock, patch
import io
import os
import subprocess

import pytest
import torch
import onnx
from onnx import helper, TensorProto
from google.protobuf.message import DecodeError

from inference_lab import pytorch_baseline as pbl
from inference_lab import tensorrt_environment as env
from inference_lab import onnx_export as exp
from inference_lab.benchmark_inputs import BenchmarkInputs


def test_loaders_default_local_no_auth_or_remote_code():
    with patch.object(pbl.AutoTokenizer, "from_pretrained") as tokenizer, \
         patch.object(pbl.AutoModelForSequenceClassification, "from_pretrained") as model:
        pbl.load_tokenizer()
        pbl.load_model()
        options = dict(revision=None, local_files_only=True, trust_remote_code=False, token=False)
        tokenizer.assert_called_once_with(pbl.DEFAULT_MODEL_NAME, **options)
        model.assert_called_once_with(pbl.DEFAULT_MODEL_NAME, use_safetensors=True, **options)
        model.return_value.to.assert_called_once_with(torch.device("cpu"))
        model.return_value.eval.assert_called_once_with()


@pytest.mark.parametrize("revision", [None, "main", "123"])
def test_unpinned_download_rejected_before_loader(revision):
    with patch.object(pbl.AutoTokenizer, "from_pretrained") as loader:
        with pytest.raises(ValueError):
            pbl.load_tokenizer(revision=revision, allow_download=True)
        loader.assert_not_called()


def test_pinned_opt_in_passed_without_network():
    revision = "a" * 40  # synthetic, not a real approved revision
    with patch.object(pbl.AutoTokenizer, "from_pretrained") as loader:
        pbl.load_tokenizer(revision=revision, allow_download=True)
        loader.assert_called_once_with(pbl.DEFAULT_MODEL_NAME, revision=revision,
            local_files_only=False, trust_remote_code=False, token=False)


def test_diagnostics_default_no_process_and_no_container_identity(monkeypatch):
    monkeypatch.setenv("CUDA_VERSION", "12.4")
    monkeypatch.setenv("TENSORRT_VERSION", "not-a-version")
    monkeypatch.setenv("TENSORRT_CONTAINER_IMAGE", "private-fixture")
    monkeypatch.setenv("TENSORRT_CONTAINER_DIGEST", "private-fixture")
    with patch.object(env, "_run_command") as run:
        result = env.inspect_tensorrt_environment()
        run.assert_not_called()
    assert result.cuda_version == "12.4"
    assert result.tensorrt_version is None
    assert result.container_image is None and result.container_digest is None


def test_diagnostic_output_is_minimized(tmp_path, monkeypatch):
    import os
    suffix = ".exe" if os.name == "nt" else ""
    for name in ("trtexec", "nvidia-smi"):
        (tmp_path / (name + suffix)).write_bytes(b"not executable; synthetic fixture")
    def fake_run(command):
        import subprocess
        stdout = ("TensorRT version: 10.3.0\nPRIVATE_SENTINEL" if "--version" in command
                  else "0, NVIDIA Test GPU, 555.12, 8.9")
        return subprocess.CompletedProcess(command, 0, stdout, "")
    with patch.object(env, "_run_command", side_effect=fake_run) as run:
        result = env.inspect_tensorrt_environment(trusted_bin_dirs=(tmp_path,))
    assert run.call_count == 2
    assert result.trtexec_path == "trtexec" + suffix
    assert result.trtexec_version_output == "TensorRT version 10.3.0"
    assert "PRIVATE_SENTINEL" not in repr(result)
    assert str(tmp_path) not in repr(result)
    assert result.gpus[0].compute_capability == "8.9"


def test_arbitrary_diagnostic_arguments_rejected(tmp_path):
    with patch.object(env.subprocess, "Popen") as popen:
        with pytest.raises(ValueError):
            env._run_command((str(tmp_path / "other"), "--unknown"))
        popen.assert_not_called()


def _inputs():
    return BenchmarkInputs(input_ids=torch.ones((1, 2), dtype=torch.long),
                           attention_mask=torch.ones((1, 2), dtype=torch.long))


def _valid_onnx(path, *, wrong_output=False, external=False):
    inputs = [helper.make_tensor_value_info(name, TensorProto.INT64, ["batch", "sequence"])
              for name in ("input_ids", "attention_mask")]
    name = "scores" if wrong_output else "logits"
    output = helper.make_tensor_value_info(name, TensorProto.FLOAT, ["batch", 2])
    axes = helper.make_tensor("axes", TensorProto.INT64, [1], [1])
    nodes = [helper.make_node("Cast", [x.name], [x.name + "_f"], to=TensorProto.FLOAT)
             for x in inputs]
    nodes += [helper.make_node("ReduceSum", [x.name + "_f", "axes"], [x.name + "_sum"], keepdims=1)
              for x in inputs]
    nodes += [helper.make_node("Concat", [x.name + "_sum" for x in inputs], [name], axis=1)]
    graph = helper.make_graph(nodes, "test", inputs, [output], initializer=[axes])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    if external:
        tensor = model.graph.initializer[0]
        tensor.ClearField("int64_data")
        tensor.data_location = TensorProto.EXTERNAL
        entry = tensor.external_data.add()
        entry.key, entry.value = "location", "never-read.bin"
    Path(path).write_bytes(model.SerializeToString())


def test_export_requires_root_and_rejects_existing_or_outside(tmp_path):
    root = tmp_path / "approved"; root.mkdir()
    existing = root / "existing.onnx"; existing.write_bytes(b"preserve")
    model = Mock()
    with patch.object(exp.torch.onnx, "export") as export:
        with pytest.raises(ValueError):
            exp.export_sequence_classifier_to_onnx(model, _inputs(), root / "new.onnx")
        with pytest.raises(ValueError):
            exp.export_sequence_classifier_to_onnx(model, _inputs(), tmp_path / "outside.onnx", output_root=root)
        with pytest.raises(FileExistsError):
            exp.export_sequence_classifier_to_onnx(model, _inputs(), existing, output_root=root)
        export.assert_not_called()
    assert existing.read_bytes() == b"preserve"


@pytest.mark.parametrize("kind", ["invalid", "sidecar", "empty"])
def test_export_rejects_invalid_or_auxiliary_artifacts(tmp_path, kind):
    model = torch.nn.Identity()
    target = tmp_path / "result.onnx"
    def fake_export(_model, _inputs, path, **kwargs):
        path = Path(path)
        if kind == "sidecar":
            _valid_onnx(path); (path.parent / "extra.bin").write_bytes(b"fixture")
        else:
            path.write_bytes(b"bad proto" if kind == "invalid" else b"")
    with patch.object(exp.torch.onnx, "export", side_effect=fake_export):
        with pytest.raises((DecodeError, RuntimeError, onnx.checker.ValidationError)):
            exp.export_sequence_classifier_to_onnx(model, _inputs(), target, output_root=tmp_path)
    assert not target.exists()


def test_export_checks_fresh_file_without_overwrite(tmp_path):
    target = tmp_path / "result.onnx"
    def fake_export(_model, _inputs, path, **kwargs):
        assert kwargs["dynamo"] is False and kwargs["opset_version"] == 18
        _valid_onnx(Path(path))
    with patch.object(exp.torch.onnx, "export", side_effect=fake_export):
        assert exp.export_sequence_classifier_to_onnx(torch.nn.Identity(), _inputs(), target,
                                                       output_root=tmp_path) == target
    onnx.checker.check_model(str(target))


def test_same_pinned_revision_for_both_loaders():
    revision = "b" * 40  # synthetic only
    with patch.object(pbl.AutoTokenizer, "from_pretrained") as tokenizer, \
         patch.object(pbl.AutoModelForSequenceClassification, "from_pretrained") as model:
        pbl.load_tokenizer(revision=revision)
        pbl.load_model(revision=revision)
        assert tokenizer.call_args.kwargs["revision"] == model.call_args.kwargs["revision"] == revision
        assert tokenizer.call_args.kwargs["local_files_only"] is True
        assert model.call_args.kwargs["local_files_only"] is True


def test_local_synthetic_model_and_tokenizer_roundtrip(tmp_path, monkeypatch):
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizer
    # Generated miniature local resource, not historical weights or a download.
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nhello\n", encoding="utf-8")
    BertTokenizer(vocab_file=str(vocab)).save_pretrained(tmp_path)
    config = BertConfig(vocab_size=6, hidden_size=8, num_hidden_layers=1,
                        num_attention_heads=2, intermediate_size=16, num_labels=2)
    BertForSequenceClassification(config).save_pretrained(tmp_path, safe_serialization=True)
    tokenizer = pbl.load_tokenizer(str(tmp_path))
    model = pbl.load_model(str(tmp_path))
    prediction = pbl.predict_text("hello", tokenizer, model)
    assert len(prediction.logits) == 2 and prediction.predicted_class_id in (0, 1)
    assert not model.training


@pytest.mark.parametrize("kind", ["normal", "overflow", "nonzero", "timeout", "invalid_utf8"])
def test_diagnostic_process_control_with_fake_pipes(tmp_path, monkeypatch, kind):
    # Exercise real drain/control logic with synthetic pipes, no real process.
    monkeypatch.setattr(env, "_OUTPUT_LIMIT", 16)
    monkeypatch.setattr(env, "_COMMAND_TIMEOUT", 0.0 if kind == "timeout" else 2.0)
    class FakeProcess:
        def __init__(self):
            self.stdout = io.BytesIO(b"x" * 17 if kind == "overflow" else b"\xff" if kind == "invalid_utf8" else b"ok")
            self.stderr = io.BytesIO(b"")
            self.returncode = None if kind == "timeout" else 1 if kind == "nonzero" else 0
            self.killed = False
        def poll(self):
            return self.returncode
        def kill(self):
            self.killed = True
            self.returncode = -9
        def wait(self, timeout=None):
            return self.returncode
    process = FakeProcess()
    tool = tmp_path / ("trtexec.exe" if os.name == "nt" else "trtexec")
    with patch.object(env.subprocess, "Popen", return_value=process) as launch:
        result = env._run_command((str(tool), "--version"))
    assert launch.call_args.kwargs["shell"] is False
    assert launch.call_args.kwargs["env"]["PATH"] == str(tmp_path)
    if kind == "normal":
        assert result is not None and result.stdout == "ok"
    else:
        assert result is None
    if kind == "timeout":
        assert process.killed


@pytest.mark.parametrize("kind", ["wrong_output", "external"])
def test_export_rejects_wrong_contract_or_external_tensor(tmp_path, kind):
    target = tmp_path / "result.onnx"
    def fake_export(_model, _inputs, path, **kwargs):
        _valid_onnx(path, wrong_output=kind == "wrong_output", external=kind == "external")
    with patch.object(exp.torch.onnx, "export", side_effect=fake_export):
        with pytest.raises((ValueError, RuntimeError)):
            exp.export_sequence_classifier_to_onnx(torch.nn.Identity(), _inputs(), target, output_root=tmp_path)
    assert not target.exists()
    assert list(tmp_path.iterdir()) == []


def test_validation_never_resolves_external_tensor(tmp_path):
    from inference_lab import onnx_validation as val
    target = tmp_path / "external.onnx"
    _valid_onnx(target, external=True)
    for operation in (val.inspect_onnx_model, val.validate_onnx_sequence_classifier):
        with patch.object(val.onnx, "load", wraps=val.onnx.load) as loader:
            with pytest.raises(RuntimeError, match="external tensor data"):
                operation(target)
            assert loader.call_args.kwargs["load_external_data"] is False
