from pathlib import Path

import onnx
import pytest
from onnx import TensorProto, helper

from inference_lab.onnx_validation import (
    OnnxTensorInfo,
    inspect_onnx_model,
    validate_onnx_sequence_classifier,
)

Shape = tuple[int | str | None, ...]


def _make_model(
    *,
    input_names: tuple[str, ...] = (
        "input_ids",
        "attention_mask",
    ),
    input_types: tuple[int, ...] = (
        TensorProto.INT64,
        TensorProto.INT64,
    ),
    input_shapes: tuple[Shape, ...] = (
        ("batch", "sequence"),
        ("batch", "sequence"),
    ),
    output_names: tuple[str, ...] = ("logits",),
    output_types: tuple[int, ...] = (TensorProto.FLOAT,),
    output_shapes: tuple[Shape, ...] = (
        ("batch", 2),
    ),
    opset_version: int = 18,
    additional_opset_domain: str | None = None,
    expose_initializer_as_input: bool = False,
) -> onnx.ModelProto:
    """Create a small checker-valid ONNX model for contract tests."""
    inputs = [
        helper.make_tensor_value_info(
            name,
            dtype,
            shape,
        )
        for name, dtype, shape in zip(
            input_names,
            input_types,
            input_shapes,
            strict=True,
        )
    ]

    outputs = [
        helper.make_tensor_value_info(
            name,
            dtype,
            shape,
        )
        for name, dtype, shape in zip(
            output_names,
            output_types,
            output_shapes,
            strict=True,
        )
    ]

    nodes = [
        helper.make_node(
            "Cast",
            inputs=[input_names[0]],
            outputs=[output_name],
            to=output_type,
        )
        for output_name, output_type in zip(
            output_names,
            output_types,
            strict=True,
        )
    ]

    initializers = []

    if expose_initializer_as_input:
        initializers.append(
            helper.make_tensor(
                name=input_names[0],
                data_type=input_types[0],
                dims=[1, 1],
                vals=[0],
            )
        )

    graph = helper.make_graph(
        nodes,
        "test_graph",
        inputs,
        outputs,
        initializer=initializers,
    )

    opsets = [
        helper.make_opsetid("", opset_version),
    ]

    if additional_opset_domain is not None:
        opsets.append(
            helper.make_opsetid(
                additional_opset_domain,
                1,
            )
        )

    return helper.make_model(
        graph,
        opset_imports=opsets,
    )


def _save_model(
    model: onnx.ModelProto,
    path: Path,
) -> Path:
    """Persist a temporary ONNX model and return its path."""
    onnx.save(model, path)
    return path


def test_inspect_onnx_model_reports_graph_information(
    tmp_path: Path,
) -> None:
    model = _make_model()
    path = _save_model(
        model,
        tmp_path / "model.onnx",
    )

    info = inspect_onnx_model(path)

    assert info.ir_version == model.ir_version
    assert info.opsets == (("ai.onnx", 18),)
    assert info.graph_name == "test_graph"
    assert info.inputs == (
        OnnxTensorInfo(
            name="input_ids",
            dtype="INT64",
            shape=("batch", "sequence"),
        ),
        OnnxTensorInfo(
            name="attention_mask",
            dtype="INT64",
            shape=("batch", "sequence"),
        ),
    )
    assert info.outputs == (
        OnnxTensorInfo(
            name="logits",
            dtype="FLOAT",
            shape=("batch", 2),
        ),
    )
    assert info.node_count == 1
    assert info.initializer_count == 0
    assert info.input_initializer_overlap == ()


def test_validate_accepts_expected_contract(
    tmp_path: Path,
) -> None:
    path = _save_model(
        _make_model(),
        tmp_path / "model.onnx",
    )

    info = validate_onnx_sequence_classifier(path)

    assert info.inputs[0].name == "input_ids"
    assert info.inputs[1].name == "attention_mask"
    assert info.outputs[0].name == "logits"


def test_validate_accepts_additional_nondefault_opset_domain(
    tmp_path: Path,
) -> None:
    path = _save_model(
        _make_model(
            additional_opset_domain="com.example",
        ),
        tmp_path / "model.onnx",
    )

    info = validate_onnx_sequence_classifier(path)

    assert ("ai.onnx", 18) in info.opsets
    assert ("com.example", 1) in info.opsets


def test_validate_rejects_wrong_default_opset(
    tmp_path: Path,
) -> None:
    path = _save_model(
        _make_model(opset_version=17),
        tmp_path / "model.onnx",
    )

    with pytest.raises(
        ValueError,
        match=(
            "expected exactly one ai.onnx opset import "
            "with version 18"
        ),
    ):
        validate_onnx_sequence_classifier(path)


def test_validate_rejects_nonpositive_expected_opset(
    tmp_path: Path,
) -> None:
    with pytest.raises(
        ValueError,
        match="expected_opset_version must be greater than 0",
    ):
        validate_onnx_sequence_classifier(
            tmp_path / "unused.onnx",
            expected_opset_version=0,
        )


def test_validate_rejects_missing_input(
    tmp_path: Path,
) -> None:
    path = _save_model(
        _make_model(
            input_names=("input_ids",),
            input_types=(TensorProto.INT64,),
            input_shapes=(("batch", "sequence"),),
        ),
        tmp_path / "model.onnx",
    )

    with pytest.raises(
        ValueError,
        match="unexpected ONNX graph inputs",
    ):
        validate_onnx_sequence_classifier(path)


def test_validate_rejects_extra_input(
    tmp_path: Path,
) -> None:
    path = _save_model(
        _make_model(
            input_names=(
                "input_ids",
                "attention_mask",
                "token_type_ids",
            ),
            input_types=(
                TensorProto.INT64,
                TensorProto.INT64,
                TensorProto.INT64,
            ),
            input_shapes=(
                ("batch", "sequence"),
                ("batch", "sequence"),
                ("batch", "sequence"),
            ),
        ),
        tmp_path / "model.onnx",
    )

    with pytest.raises(
        ValueError,
        match="unexpected ONNX graph inputs",
    ):
        validate_onnx_sequence_classifier(path)


def test_validate_rejects_reversed_input_order(
    tmp_path: Path,
) -> None:
    path = _save_model(
        _make_model(
            input_names=(
                "attention_mask",
                "input_ids",
            ),
        ),
        tmp_path / "model.onnx",
    )

    with pytest.raises(
        ValueError,
        match="unexpected ONNX graph inputs",
    ):
        validate_onnx_sequence_classifier(path)


def test_validate_rejects_wrong_input_dtype(
    tmp_path: Path,
) -> None:
    path = _save_model(
        _make_model(
            input_types=(
                TensorProto.INT32,
                TensorProto.INT64,
            ),
        ),
        tmp_path / "model.onnx",
    )

    with pytest.raises(
        ValueError,
        match="unexpected ONNX graph inputs",
    ):
        validate_onnx_sequence_classifier(path)


def test_validate_rejects_wrong_input_shape(
    tmp_path: Path,
) -> None:
    path = _save_model(
        _make_model(
            input_shapes=(
                ("batch", "tokens"),
                ("batch", "sequence"),
            ),
        ),
        tmp_path / "model.onnx",
    )

    with pytest.raises(
        ValueError,
        match="unexpected ONNX graph inputs",
    ):
        validate_onnx_sequence_classifier(path)


def test_validate_rejects_extra_output(
    tmp_path: Path,
) -> None:
    path = _save_model(
        _make_model(
            output_names=(
                "logits",
                "hidden_state",
            ),
            output_types=(
                TensorProto.FLOAT,
                TensorProto.FLOAT,
            ),
            output_shapes=(
                ("batch", 2),
                ("batch", 2),
            ),
        ),
        tmp_path / "model.onnx",
    )

    with pytest.raises(
        ValueError,
        match="unexpected ONNX graph outputs",
    ):
        validate_onnx_sequence_classifier(path)


def test_validate_rejects_wrong_output_name(
    tmp_path: Path,
) -> None:
    path = _save_model(
        _make_model(
            output_names=("scores",),
        ),
        tmp_path / "model.onnx",
    )

    with pytest.raises(
        ValueError,
        match="unexpected ONNX graph outputs",
    ):
        validate_onnx_sequence_classifier(path)


def test_validate_rejects_wrong_output_dtype(
    tmp_path: Path,
) -> None:
    path = _save_model(
        _make_model(
            output_types=(TensorProto.DOUBLE,),
        ),
        tmp_path / "model.onnx",
    )

    with pytest.raises(
        ValueError,
        match="unexpected ONNX graph outputs",
    ):
        validate_onnx_sequence_classifier(path)


def test_validate_rejects_wrong_output_shape(
    tmp_path: Path,
) -> None:
    path = _save_model(
        _make_model(
            output_shapes=(("batch", 3),),
        ),
        tmp_path / "model.onnx",
    )

    with pytest.raises(
        ValueError,
        match="unexpected ONNX graph outputs",
    ):
        validate_onnx_sequence_classifier(path)


def test_validate_rejects_initializer_exposed_as_input(
    tmp_path: Path,
) -> None:
    path = _save_model(
        _make_model(
            expose_initializer_as_input=True,
        ),
        tmp_path / "model.onnx",
    )

    with pytest.raises(
        ValueError,
        match="ONNX graph inputs must not overlap initializers",
    ):
        validate_onnx_sequence_classifier(path)


def test_validate_rejects_checker_invalid_model(
    tmp_path: Path,
) -> None:
    model = _make_model()

    # Make the graph structurally invalid by referencing a tensor that is
    # neither a graph input nor an initializer.
    model.graph.node[0].input[0] = "missing_tensor"

    path = _save_model(
        model,
        tmp_path / "invalid.onnx",
    )

    with pytest.raises(onnx.checker.ValidationError):
        validate_onnx_sequence_classifier(path)