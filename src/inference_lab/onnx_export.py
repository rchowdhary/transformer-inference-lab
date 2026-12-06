import os
import stat
import tempfile
from pathlib import Path
from typing import cast

import onnx
import torch
from torch import Tensor, nn

from inference_lab.benchmark_inputs import BenchmarkInputs
from inference_lab.pytorch_baseline import SequenceClassifierProtocol

DEFAULT_ONNX_OPSET_VERSION = 18

ONNX_INPUT_NAMES = ("input_ids", "attention_mask")
ONNX_OUTPUT_NAMES = ("logits",)

ONNX_DYNAMIC_AXES = {
    "input_ids": {
        0: "batch",
        1: "sequence",
    },
    "attention_mask": {
        0: "batch",
        1: "sequence",
    },
    "logits": {
        0: "batch",
    },
}


class _LogitsOnlyWrapper(nn.Module):
    """Expose only classifier logits as the ONNX model output."""

    def __init__(self, model: SequenceClassifierProtocol) -> None:
        super().__init__()
        self.model = cast(nn.Module, model)

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
    ) -> Tensor:
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        return cast(Tensor, outputs.logits)


def _validate_export_inputs(inputs: BenchmarkInputs) -> None:
    """Validate the tensor contract required by the ONNX exporter."""
    if inputs.input_ids.ndim != 2:
        raise ValueError("input_ids must have shape [batch, sequence]")

    if inputs.attention_mask.ndim != 2:
        raise ValueError("attention_mask must have shape [batch, sequence]")

    if inputs.input_ids.shape != inputs.attention_mask.shape:
        raise ValueError(
            "input_ids and attention_mask must have identical shapes"
        )

    if inputs.input_ids.dtype != torch.int64:
        raise ValueError("input_ids must have dtype torch.int64")

    if inputs.attention_mask.dtype != torch.int64:
        raise ValueError("attention_mask must have dtype torch.int64")

    if inputs.input_ids.device.type != "cpu":
        raise ValueError("input_ids must be on CPU")

    if inputs.attention_mask.device.type != "cpu":
        raise ValueError("attention_mask must be on CPU")


def _ordinary_directory(path: Path) -> None:
    """Reject symlink/reparse directories along the existing path chain."""
    for part in (*reversed(path.parents), path):
        info = part.lstat()
        if (not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode)
                or getattr(info, "st_file_attributes", 0) & 0x400):
            raise ValueError("output path requires ordinary directories")


def _contains_external_tensor(message) -> bool:
    # Walk all present protobuf message fields, including nested graphs.
    if isinstance(message, onnx.TensorProto):
        if message.data_location == onnx.TensorProto.EXTERNAL or message.external_data:
            return True
    for field, value in message.ListFields():
        if field.type == field.TYPE_MESSAGE:
            repeated = (field.is_repeated if hasattr(field, "is_repeated")
                        else field.label == field.LABEL_REPEATED)
            children = value if repeated else (value,)
            if any(_contains_external_tensor(child) for child in children):
                return True
    return False


def _prepare_destination(output_path: str | Path, output_root: str | Path | None) -> Path:
    if output_root is None:
        raise ValueError("an explicitly approved output_root is required")
    raw_root, raw_path = Path(output_root), Path(output_path)
    if ".." in raw_root.parts or ".." in raw_path.parts:
        raise ValueError("parent traversal is not allowed")
    root, destination = raw_root.absolute(), raw_path.absolute()
    _ordinary_directory(root)
    if destination.suffix.lower() != ".onnx":
        raise ValueError("output_path must have an .onnx extension")
    if not destination.is_relative_to(root) or destination == root:
        raise ValueError("output_path must be inside output_root")
    # Refuse ambiguous Windows stream names or reserved/special path components.
    if any(":" in part or part.endswith((" ", ".")) or Path(part).is_reserved()
           for part in destination.relative_to(root).parts):
        raise ValueError("unsafe destination name")
    parent = root
    for part in destination.relative_to(root).parts[:-1]:
        parent = parent / part
        parent.mkdir(exist_ok=True)
        _ordinary_directory(parent)
    if os.path.lexists(destination):
        raise FileExistsError("refusing to replace an existing ONNX destination")
    return destination


def export_sequence_classifier_to_onnx(
    model: SequenceClassifierProtocol,
    inputs: BenchmarkInputs,
    output_path: str | Path,
    *,
    opset_version: int = DEFAULT_ONNX_OPSET_VERSION,
    output_root: str | Path | None = None,
) -> Path:
    """Export under a caller-approved existing root; never replace a file.

    Relative paths are relative to the working directory. The caller must
    select a private/approved generated-artifact root, not historical source.
    Structural validation is not numerical equivalence verification.
    """
    _validate_export_inputs(inputs)

    if isinstance(opset_version, bool) or not isinstance(opset_version, int) or opset_version <= 0:
        raise ValueError("opset_version must be greater than 0")

    resolved_output_path = _prepare_destination(output_path, output_root)

    model.eval()
    export_model = _LogitsOnlyWrapper(model)
    export_model.eval()

    # PyTorch 2.5.1's torch.export-based ONNX path cannot translate the
    # symbolic aten.expand generated by this DistilBERT graph. Use the
    # legacy exporter explicitly rather than relying on an implicit fallback.
    # Export to a newly created private staging directory on the same volume.
    # Publish only a fresh, nonempty, structurally checked single-file model.
    with tempfile.TemporaryDirectory(prefix=".onnx-review-", dir=resolved_output_path.parent) as temp:
        staged = Path(temp) / "model.onnx"
        torch.onnx.export(
            export_model,
            (
                inputs.input_ids,
                inputs.attention_mask,
            ),
            str(staged),
            input_names=list(ONNX_INPUT_NAMES),
            output_names=list(ONNX_OUTPUT_NAMES),
            opset_version=opset_version,
            dynamo=False,
            dynamic_axes=ONNX_DYNAMIC_AXES,
        )
        info = staged.lstat()
        if (not stat.S_ISREG(info.st_mode) or info.st_size <= 0
                or getattr(info, "st_file_attributes", 0) & 0x400):
            raise RuntimeError("export did not produce a fresh ordinary nonempty file")
        if set(Path(temp).iterdir()) != {staged}:
            raise RuntimeError("auxiliary export artifacts are not approved")
        artifact = onnx.load(str(staged), load_external_data=False)
        if _contains_external_tensor(artifact):
            raise RuntimeError("external tensor data is not approved")
        # Import here: onnx_validation imports the public export constants.
        from inference_lab.onnx_validation import _validate_sequence_classifier_model

        _validate_sequence_classifier_model(artifact, expected_opset_version=opset_version)
        _ordinary_directory(resolved_output_path.parent)
        # Atomic no-clobber publication on a filesystem supporting hard links.
        # No fallback to overwrite; failures leave the destination untouched.
        os.link(staged, resolved_output_path)

    return resolved_output_path
