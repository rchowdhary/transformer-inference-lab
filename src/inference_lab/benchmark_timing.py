"""CPU benchmark timing utilities for PyTorch inference."""

from __future__ import annotations

import math
import statistics
import time
from dataclasses import dataclass
from typing import Protocol

import torch

from inference_lab.benchmark_inputs import BenchmarkInputs


class BenchmarkModelProtocol(Protocol):
    """Minimal model interface required by the benchmark harness."""

    def eval(self) -> object:
        """Place the model in evaluation mode."""
        ...

    def __call__(self, **inputs: torch.Tensor) -> object:
        """Run model inference."""
        ...


@dataclass(frozen=True)
class BenchmarkTimingResult:
    """Timing statistics from a measured inference benchmark."""

    latency_ms: tuple[float, ...]
    mean_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    throughput_examples_per_second: float


def _validate_iteration_count(
    name: str,
    value: int,
    *,
    minimum: int,
) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")

    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")


def _validate_inputs(inputs: BenchmarkInputs) -> int:
    if inputs.input_ids.ndim != 2:
        raise ValueError("input_ids must be a 2D tensor.")

    if inputs.attention_mask.ndim != 2:
        raise ValueError("attention_mask must be a 2D tensor.")

    if inputs.input_ids.shape != inputs.attention_mask.shape:
        raise ValueError(
            "input_ids and attention_mask must have identical shapes."
        )

    batch_size = inputs.input_ids.shape[0]

    if batch_size <= 0:
        raise ValueError("Input batch size must be greater than zero.")

    if inputs.input_ids.device.type != "cpu":
        raise ValueError("input_ids must be on the CPU.")

    if inputs.attention_mask.device.type != "cpu":
        raise ValueError("attention_mask must be on the CPU.")

    return batch_size


def _percentile(values: tuple[float, ...], percentile: float) -> float:
    """Calculate a percentile using linear interpolation."""
    if not values:
        raise ValueError("Cannot calculate a percentile of empty values.")

    sorted_values = sorted(values)

    if len(sorted_values) == 1:
        return sorted_values[0]

    rank = (len(sorted_values) - 1) * (percentile / 100.0)
    lower_index = math.floor(rank)
    upper_index = math.ceil(rank)

    if lower_index == upper_index:
        return sorted_values[lower_index]

    fraction = rank - lower_index
    lower_value = sorted_values[lower_index]
    upper_value = sorted_values[upper_index]

    return lower_value + fraction * (upper_value - lower_value)


def benchmark_model(
    model: BenchmarkModelProtocol,
    inputs: BenchmarkInputs,
    *,
    warmup_iterations: int = 5,
    measured_iterations: int = 50,
) -> BenchmarkTimingResult:
    """Benchmark repeated CPU model inference on pre-created inputs.

    Model loading, tokenization, and input construction are expected to have
    occurred before this function is called. Warmup iterations are executed
    but excluded from all reported timing statistics.
    """
    _validate_iteration_count(
        "warmup_iterations",
        warmup_iterations,
        minimum=0,
    )
    _validate_iteration_count(
        "measured_iterations",
        measured_iterations,
        minimum=1,
    )
    batch_size = _validate_inputs(inputs)

    model.eval()

    elapsed_ns_values: list[int] = []

    with torch.inference_mode():
        for _ in range(warmup_iterations):
            model(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
            )

        for _ in range(measured_iterations):
            start_ns = time.perf_counter_ns()

            model(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
            )

            end_ns = time.perf_counter_ns()
            elapsed_ns_values.append(end_ns - start_ns)

    total_elapsed_ns = sum(elapsed_ns_values)

    if total_elapsed_ns <= 0:
        raise RuntimeError("Total measured inference time must be positive.")

    latency_ms = tuple(
        elapsed_ns / 1_000_000.0
        for elapsed_ns in elapsed_ns_values
    )

    total_examples = batch_size * measured_iterations
    total_elapsed_seconds = total_elapsed_ns / 1_000_000_000.0

    return BenchmarkTimingResult(
        latency_ms=latency_ms,
        mean_latency_ms=statistics.fmean(latency_ms),
        p50_latency_ms=_percentile(latency_ms, 50.0),
        p95_latency_ms=_percentile(latency_ms, 95.0),
        p99_latency_ms=_percentile(latency_ms, 99.0),
        throughput_examples_per_second=(
            total_examples / total_elapsed_seconds
        ),
    )