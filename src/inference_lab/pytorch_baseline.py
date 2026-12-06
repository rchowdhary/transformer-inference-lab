import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol, cast

import torch
from torch import Tensor
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DEFAULT_MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"


class TokenizerProtocol(Protocol):
    def __call__(
        self,
        text: str,
        *,
        return_tensors: str,
    ) -> Mapping[str, Tensor]: ...


class ModelConfigProtocol(Protocol):
    id2label: Mapping[int, str]


class ClassifierOutputProtocol(Protocol):
    logits: Tensor


class SequenceClassifierProtocol(Protocol):
    config: ModelConfigProtocol

    def eval(self) -> "SequenceClassifierProtocol": ...

    def __call__(self, **inputs: Tensor) -> ClassifierOutputProtocol: ...


@dataclass(frozen=True)
class PredictionResult:
    logits: tuple[float, ...]
    predicted_class_id: int
    predicted_label: str


def _loader_options(revision: str | None, allow_download: bool) -> dict[str, object]:
    """Local/cache only by default; remote retrieval requires a pinned commit.

    A pinned revision is a prospective selection, not proof of historical use.
    Only caller-reviewed resources and local directories are supported.
    """
    if not isinstance(allow_download, bool):
        raise TypeError("allow_download must be a bool")
    if revision is not None and (
        not isinstance(revision, str) or re.fullmatch(r"[0-9a-fA-F]{40}", revision) is None
    ):
        raise ValueError("revision must be a full 40-character commit hash")
    if allow_download and revision is None:
        raise ValueError("downloads require an explicitly reviewed commit revision")
    return {
        "revision": revision,
        "local_files_only": not allow_download,
        "trust_remote_code": False,
        "token": False,
    }


def load_tokenizer(
    model_name: str = DEFAULT_MODEL_NAME,
    *,
    revision: str | None = None,
    allow_download: bool = False,
) -> TokenizerProtocol:
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, **_loader_options(revision, allow_download)
    )
    return cast(TokenizerProtocol, tokenizer)


def load_model(
    model_name: str = DEFAULT_MODEL_NAME,
    *,
    revision: str | None = None,
    allow_download: bool = False,
) -> SequenceClassifierProtocol:
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, use_safetensors=True, **_loader_options(revision, allow_download)
    )
    model.to(torch.device("cpu"))
    model.eval()
    return cast(SequenceClassifierProtocol, model)


def predict_text(
    text: str,
    tokenizer: TokenizerProtocol,
    model: SequenceClassifierProtocol,
) -> PredictionResult:
    if not text.strip():
        raise ValueError("text must not be empty")

    inputs = tokenizer(text, return_tensors="pt")

    with torch.inference_mode():
        outputs = model(**inputs)

    logits = outputs.logits

    if logits.ndim != 2 or logits.shape[0] != 1:
        raise ValueError(
            "Expected logits with shape (1, num_classes), "
            f"received {tuple(logits.shape)}"
        )

    predicted_class_id = int(torch.argmax(logits, dim=-1).item())
    predicted_label = model.config.id2label[predicted_class_id]

    return PredictionResult(
        logits=tuple(float(value) for value in logits[0].tolist()),
        predicted_class_id=predicted_class_id,
        predicted_label=predicted_label,
    )