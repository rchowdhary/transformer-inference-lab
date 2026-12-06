from dataclasses import dataclass
from pathlib import Path

import onnx
from onnx import ModelProto, TensorProto, ValueInfoProto

from inference_lab.onnx_export import (
    DEFAULT_ONNX_OPSET_VERSION,
    ONNX_INPUT_NAMES,
    ONNX_OUTPUT_NAMES,
    _contains_external_tensor,
)

OnnxDimension = int | str | None


@dataclass(frozen=True)
class OnnxTensorInfo:
    """Describe one ONNX graph tensor interface."""

    name: str
    dtype: str
    shape: tuple[OnnxDimension, ...]


@dataclass(frozen=True)
class OnnxGraphInfo:
    """Describe the externally relevant structure of an ONNX graph."""

    ir_version: int
    opsets: tuple[tuple[str, int], ...]
    graph_name: str
    inputs: tuple[OnnxTensorInfo, ...]
    outputs: tuple[OnnxTensorInfo, ...]
    node_count: int
    initializer_count: int
    input_initializer_overlap: tuple[str, ...]


def _normalize_opset_domain(domain: str) -> str:
    """Return the canonical display name for an ONNX opset domain."""
    return domain or "ai.onnx"


def _tensor_shape(value_info: ValueInfoProto) -> tuple[OnnxDimension, ...]:
    """Extract symbolic and concrete dimensions from ONNX value info."""
    dimensions: list[OnnxDimension] = []

    for dimension in value_info.type.tensor_type.shape.dim:
        if dimension.dim_param:
            dimensions.append(dimension.dim_param)
        elif dimension.HasField("dim_value"):
            dimensions.append(dimension.dim_value)
        else:
            dimensions.append(None)

    return tuple(dimensions)


def _tensor_info(value_info: ValueInfoProto) -> OnnxTensorInfo:
    """Convert ONNX value info into a stable inspection representation."""
    tensor_type = value_info.type.tensor_type

    return OnnxTensorInfo(
        name=value_info.name,
        dtype=TensorProto.DataType.Name(tensor_type.elem_type),
        shape=_tensor_shape(value_info),
    )


def _inspect_model(model: ModelProto) -> OnnxGraphInfo:
    """Inspect an already-loaded ONNX model."""
    initializer_names = {initializer.name for initializer in model.graph.initializer}
    input_names = {value_info.name for value_info in model.graph.input}

    return OnnxGraphInfo(
        ir_version=model.ir_version,
        opsets=tuple(
            (
                _normalize_opset_domain(opset.domain),
                opset.version,
            )
            for opset in model.opset_import
        ),
        graph_name=model.graph.name,
        inputs=tuple(_tensor_info(value_info) for value_info in model.graph.input),
        outputs=tuple(
            _tensor_info(value_info) for value_info in model.graph.output
        ),
        node_count=len(model.graph.node),
        initializer_count=len(model.graph.initializer),
        input_initializer_overlap=tuple(
            sorted(input_names & initializer_names)
        ),
    )


def _load_self_contained_model(path: str | Path) -> ModelProto:
    """Do not resolve external tensor locations from supplied artifacts."""
    model = onnx.load(Path(path), load_external_data=False)
    if _contains_external_tensor(model):
        raise RuntimeError("external tensor data is not approved")
    return model


def inspect_onnx_model(path: str | Path) -> OnnxGraphInfo:
    """Load and inspect an ONNX model without enforcing project contract."""
    return _inspect_model(_load_self_contained_model(path))


def validate_onnx_sequence_classifier(
    path: str | Path,
    *,
    expected_opset_version: int = DEFAULT_ONNX_OPSET_VERSION,
) -> OnnxGraphInfo:
    """Validate the ONNX sequence-classifier graph and interface contract."""
    if expected_opset_version <= 0:
        raise ValueError("expected_opset_version must be greater than 0")

    return _validate_sequence_classifier_model(
        _load_self_contained_model(path),
        expected_opset_version=expected_opset_version,
    )


def _validate_sequence_classifier_model(
    model: ModelProto, *, expected_opset_version: int,
) -> OnnxGraphInfo:
    if _contains_external_tensor(model):
        raise RuntimeError("external tensor data is not approved")
    onnx.checker.check_model(model)

    info = _inspect_model(model)

    default_opset_versions = tuple(
        version
        for domain, version in info.opsets
        if domain == "ai.onnx"
    )

    if default_opset_versions != (expected_opset_version,):
        raise ValueError(
            "expected exactly one ai.onnx opset import with version "
            f"{expected_opset_version}, got {default_opset_versions}"
        )

    expected_inputs = (
        OnnxTensorInfo(
            name=ONNX_INPUT_NAMES[0],
            dtype="INT64",
            shape=("batch", "sequence"),
        ),
        OnnxTensorInfo(
            name=ONNX_INPUT_NAMES[1],
            dtype="INT64",
            shape=("batch", "sequence"),
        ),
    )

    if info.inputs != expected_inputs:
        raise ValueError(
            f"unexpected ONNX graph inputs: {info.inputs!r}"
        )

    expected_outputs = (
        OnnxTensorInfo(
            name=ONNX_OUTPUT_NAMES[0],
            dtype="FLOAT",
            shape=("batch", 2),
        ),
    )

    if info.outputs != expected_outputs:
        raise ValueError(
            f"unexpected ONNX graph outputs: {info.outputs!r}"
        )

    if info.input_initializer_overlap:
        raise ValueError(
            "ONNX graph inputs must not overlap initializers: "
            f"{info.input_initializer_overlap!r}"
        )

    return info