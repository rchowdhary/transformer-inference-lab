from collections.abc import Mapping

import pytest
import torch
from torch import Tensor

from inference_lab.pytorch_baseline import PredictionResult, predict_text


class FakeTokenizer:
    def __call__(
        self,
        text: str,
        *,
        return_tensors: str,
    ) -> Mapping[str, Tensor]:
        assert text
        assert return_tensors == "pt"

        return {
            "input_ids": torch.tensor([[101, 102]]),
            "attention_mask": torch.tensor([[1, 1]]),
        }


class FakeConfig:
    id2label = {
        0: "NEGATIVE",
        1: "POSITIVE",
    }


class FakeOutput:
    def __init__(self, logits: Tensor) -> None:
        self.logits = logits


class FakeModel:
    config = FakeConfig()

    def eval(self) -> "FakeModel":
        return self

    def __call__(self, **inputs: Tensor) -> FakeOutput:
        assert set(inputs) == {"input_ids", "attention_mask"}
        assert torch.is_inference_mode_enabled()

        return FakeOutput(
            torch.tensor([[-3.0, 4.0]], dtype=torch.float32)
        )


def test_predict_text_returns_expected_prediction() -> None:
    result = predict_text(
        "This is excellent.",
        FakeTokenizer(),
        FakeModel(),
    )

    assert result == PredictionResult(
        logits=(-3.0, 4.0),
        predicted_class_id=1,
        predicted_label="POSITIVE",
    )


def test_predict_text_rejects_empty_text() -> None:
    with pytest.raises(ValueError, match="text must not be empty"):
        predict_text(
            "   ",
            FakeTokenizer(),
            FakeModel(),
        )


class BadShapeModel:
    config = FakeConfig()

    def eval(self) -> "BadShapeModel":
        return self

    def __call__(self, **inputs: Tensor) -> FakeOutput:
        return FakeOutput(
            torch.tensor([1.0, 2.0], dtype=torch.float32)
        )


def test_predict_text_rejects_unexpected_logit_shape() -> None:
    with pytest.raises(
        ValueError,
        match="Expected logits with shape",
    ):
        predict_text(
            "This is excellent.",
            FakeTokenizer(),
            BadShapeModel(),
        )