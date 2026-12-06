from pathlib import Path

import pytest
import numpy as np
import onnxruntime as ort
import torch
from torch import Tensor, nn
from transformers.modeling_outputs import SequenceClassifierOutput

from inference_lab.benchmark_inputs import BenchmarkInputs
from inference_lab.onnx_export import export_sequence_classifier_to_onnx


class _TinySequenceClassifier(nn.Module):
    """Small classifier used to exercise the real ONNX exporter."""

    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(32, 4)
        self.classifier = nn.Linear(4, 2)

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
    ) -> SequenceClassifierOutput:
        embeddings = self.embedding(input_ids)

        mask = attention_mask.unsqueeze(-1).to(embeddings.dtype)
        masked_embeddings = embeddings * mask

        pooled = masked_embeddings.sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        logits = self.classifier(pooled)

        return SequenceClassifierOutput(logits=logits)


def _valid_inputs() -> BenchmarkInputs:
    return BenchmarkInputs(
        input_ids=torch.tensor(
            [
                [1, 2, 3, 4],
                [4, 3, 2, 1],
            ],
            dtype=torch.int64,
        ),
        attention_mask=torch.ones(
            (2, 4),
            dtype=torch.int64,
        ),
    )


def test_export_sequence_classifier_to_onnx_creates_model(
    tmp_path: Path,
) -> None:
    torch.manual_seed(42)

    model = _TinySequenceClassifier()
    inputs = _valid_inputs()
    output_path = tmp_path / "nested" / "tiny_classifier.onnx"

    result = export_sequence_classifier_to_onnx(
        model,
        inputs,
        output_path,
                 output_root=tmp_path,
    )

    assert result == output_path
    assert output_path.is_file()
    assert output_path.stat().st_size > 0

    from inference_lab.onnx_validation import validate_onnx_sequence_classifier

    validate_onnx_sequence_classifier(output_path)
    session = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    # Two shapes exercise both exported dynamic axes. These are synthetic tests,
    # not a reproduction of the historical DistilBERT experiment.
    for case in (inputs, BenchmarkInputs(
        input_ids=torch.tensor([[1, 2, 3]], dtype=torch.int64),
        attention_mask=torch.tensor([[1, 1, 0]], dtype=torch.int64),
    )):
        with torch.inference_mode():
            expected = model(input_ids=case.input_ids, attention_mask=case.attention_mask).logits.numpy()
        actual, = session.run(["logits"], {
            "input_ids": case.input_ids.numpy(),
            "attention_mask": case.attention_mask.numpy(),
        })
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)


def test_export_rejects_non_2d_input_ids(tmp_path: Path) -> None:
    inputs = BenchmarkInputs(
        input_ids=torch.tensor([1, 2, 3], dtype=torch.int64),
        attention_mask=torch.ones((1, 3), dtype=torch.int64),
    )

    with pytest.raises(
        ValueError,
        match=r"input_ids must have shape \[batch, sequence\]",
    ):
        export_sequence_classifier_to_onnx(
            _TinySequenceClassifier(),
            inputs,
            tmp_path / "model.onnx",
            output_root=tmp_path,
        )


def test_export_rejects_non_2d_attention_mask(tmp_path: Path) -> None:
    inputs = BenchmarkInputs(
        input_ids=torch.ones((1, 3), dtype=torch.int64),
        attention_mask=torch.tensor([1, 1, 1], dtype=torch.int64),
    )

    with pytest.raises(
        ValueError,
        match=r"attention_mask must have shape \[batch, sequence\]",
    ):
        export_sequence_classifier_to_onnx(
            _TinySequenceClassifier(),
            inputs,
            tmp_path / "model.onnx",
            output_root=tmp_path,
        )


def test_export_rejects_mismatched_input_shapes(tmp_path: Path) -> None:
    inputs = BenchmarkInputs(
        input_ids=torch.ones((2, 4), dtype=torch.int64),
        attention_mask=torch.ones((2, 3), dtype=torch.int64),
    )

    with pytest.raises(
        ValueError,
        match="input_ids and attention_mask must have identical shapes",
    ):
        export_sequence_classifier_to_onnx(
            _TinySequenceClassifier(),
            inputs,
            tmp_path / "model.onnx",
            output_root=tmp_path,
        )


def test_export_rejects_non_int64_input_ids(tmp_path: Path) -> None:
    inputs = BenchmarkInputs(
        input_ids=torch.ones((2, 4), dtype=torch.int32),
        attention_mask=torch.ones((2, 4), dtype=torch.int64),
    )

    with pytest.raises(
        ValueError,
        match="input_ids must have dtype torch.int64",
    ):
        export_sequence_classifier_to_onnx(
            _TinySequenceClassifier(),
            inputs,
            tmp_path / "model.onnx",
            output_root=tmp_path,
        )


def test_export_rejects_non_int64_attention_mask(tmp_path: Path) -> None:
    inputs = BenchmarkInputs(
        input_ids=torch.ones((2, 4), dtype=torch.int64),
        attention_mask=torch.ones((2, 4), dtype=torch.int32),
    )

    with pytest.raises(
        ValueError,
        match="attention_mask must have dtype torch.int64",
    ):
        export_sequence_classifier_to_onnx(
            _TinySequenceClassifier(),
            inputs,
            tmp_path / "model.onnx",
            output_root=tmp_path,
        )


def test_export_rejects_non_onnx_output_path(tmp_path: Path) -> None:
    with pytest.raises(
        ValueError,
        match=r"output_path must have an \.onnx extension",
    ):
        export_sequence_classifier_to_onnx(
            _TinySequenceClassifier(),
            _valid_inputs(),
            tmp_path / "model.bin",
            output_root=tmp_path,
        )


def test_export_rejects_nonpositive_opset_version(tmp_path: Path) -> None:
    with pytest.raises(
        ValueError,
        match="opset_version must be greater than 0",
    ):
        export_sequence_classifier_to_onnx(
            _TinySequenceClassifier(),
            _valid_inputs(),
            tmp_path / "model.onnx",
            opset_version=0,
            output_root=tmp_path,
        )