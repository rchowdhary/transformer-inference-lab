from dataclasses import dataclass
from typing import Protocol

import torch
from torch import Tensor

DEFAULT_BENCHMARK_SEED = 42


class BenchmarkTokenizerProtocol(Protocol):
    """Tokenizer metadata required to construct benchmark inputs."""

    model_max_length: int
    vocab_size: int
    cls_token_id: int | None
    sep_token_id: int | None
    all_special_ids: list[int]


@dataclass(frozen=True)
class BenchmarkInputs:
    """Deterministic tensor inputs for transformer benchmarking."""

    input_ids: Tensor
    attention_mask: Tensor


def create_benchmark_inputs(
    tokenizer: BenchmarkTokenizerProtocol,
    batch_size: int,
    sequence_length: int,
    *,
    seed: int = DEFAULT_BENCHMARK_SEED,
) -> BenchmarkInputs:
    """Create deterministic, fully active CPU inputs for benchmarking."""
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than 0")

    if sequence_length < 2:
        raise ValueError(
            "sequence_length must be at least 2 to include [CLS] and [SEP]"
        )

    if sequence_length > tokenizer.model_max_length:
        raise ValueError(
            "sequence_length cannot exceed tokenizer.model_max_length "
            f"({tokenizer.model_max_length})"
        )

    if tokenizer.vocab_size <= 0:
        raise ValueError("tokenizer.vocab_size must be greater than 0")

    cls_token_id = tokenizer.cls_token_id
    sep_token_id = tokenizer.sep_token_id

    if cls_token_id is None:
        raise ValueError("tokenizer must define cls_token_id")

    if sep_token_id is None:
        raise ValueError("tokenizer must define sep_token_id")

    if not 0 <= cls_token_id < tokenizer.vocab_size:
        raise ValueError("cls_token_id must be within the tokenizer vocabulary")

    if not 0 <= sep_token_id < tokenizer.vocab_size:
        raise ValueError("sep_token_id must be within the tokenizer vocabulary")

    special_token_ids = {
        token_id
        for token_id in tokenizer.all_special_ids
        if 0 <= token_id < tokenizer.vocab_size
    }
    special_token_ids.update((cls_token_id, sep_token_id))

    safe_token_id = next(
        (
            token_id
            for token_id in range(tokenizer.vocab_size)
            if token_id not in special_token_ids
        ),
        None,
    )
    if safe_token_id is None:
        raise ValueError("tokenizer vocabulary contains no non-special token IDs")

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)

    input_ids = torch.randint(
        low=0,
        high=tokenizer.vocab_size,
        size=(batch_size, sequence_length),
        generator=generator,
        dtype=torch.long,
    )

    for special_token_id in special_token_ids:
        input_ids.masked_fill_(input_ids == special_token_id, safe_token_id)

    input_ids[:, 0] = cls_token_id
    input_ids[:, -1] = sep_token_id

    attention_mask = torch.ones_like(input_ids, dtype=torch.long)

    return BenchmarkInputs(
        input_ids=input_ids,
        attention_mask=attention_mask,
    )