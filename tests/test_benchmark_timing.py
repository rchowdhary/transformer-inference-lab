"""Tests for the PyTorch CPU benchmark timing harness."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch

from inference_lab.benchmark_inputs import BenchmarkInputs
from inference_lab.benchmark_timing import benchmark_model


class FakeModel:
    """Network-independent fake model for benchmark tests."""

    def __init__(self) -> None:
        self.eval_calls = 0
        self.inference_calls = 0
        self.inference_mode_states: list[bool] = []

    def eval(self) -> FakeModel:
        self.eval_calls += 1
        return self

    def __call__(self, **inputs: torch.Tensor) -> object:
        assert "input_ids" in inputs
        assert "attention_mask" in inputs

        self.inference_calls += 1
        self.inference_mode_states.append(
            torch.is_inference_mode_enabled()
        )

        return object()


def _make_inputs(batch_size: int = 2) -> BenchmarkInputs:
    return BenchmarkInputs(
        input_ids=torch.ones(
            (batch_size, 4),
            dtype=torch.long,
        ),
        attention_mask=torch.ones(
            (batch_size, 4),
            dtype=torch.long,
        ),
    )


def test_benchmark_runs_warmup_and_measured_iterations() -> None:
    model = FakeModel()
    inputs = _make_inputs()

    with patch(
        "inference_lab.benchmark_timing.time.perf_counter_ns",
        side_effect=[
            1_000_000,
            2_000_000,
            3_000_000,
            4_000_000,
        ],
    ):
        result = benchmark_model(
            model,
            inputs,
            warmup_iterations=3,
            measured_iterations=2,
        )

    assert model.eval_calls == 1
    assert model.inference_calls == 5
    assert len(result.latency_ms) == 2


def test_benchmark_runs_all_inference_in_inference_mode() -> None:
    model = FakeModel()
    inputs = _make_inputs()

    with patch(
        "inference_lab.benchmark_timing.time.perf_counter_ns",
        side_effect=[
            1_000_000,
            2_000_000,
        ],
    ):
        benchmark_model(
            model,
            inputs,
            warmup_iterations=2,
            measured_iterations=1,
        )

    assert model.inference_mode_states == [True, True, True]


def test_benchmark_calculates_statistics_and_throughput() -> None:
    model = FakeModel()
    inputs = _make_inputs(batch_size=4)

    with patch(
        "inference_lab.benchmark_timing.time.perf_counter_ns",
        side_effect=[
            1_000_000,
            2_000_000,
            5_000_000,
            7_000_000,
        ],
    ):
        result = benchmark_model(
            model,
            inputs,
            warmup_iterations=0,
            measured_iterations=2,
        )

    assert result.latency_ms == pytest.approx((1.0, 2.0))
    assert result.mean_latency_ms == pytest.approx(1.5)
    assert result.p50_latency_ms == pytest.approx(1.5)
    assert result.p95_latency_ms == pytest.approx(1.95)
    assert result.p99_latency_ms == pytest.approx(1.99)
    assert result.throughput_examples_per_second == pytest.approx(
        8 / 0.003
    )


def test_benchmark_allows_zero_warmup_iterations() -> None:
    model = FakeModel()
    inputs = _make_inputs()

    with patch(
        "inference_lab.benchmark_timing.time.perf_counter_ns",
        side_effect=[
            1_000_000,
            2_000_000,
        ],
    ):
        result = benchmark_model(
            model,
            inputs,
            warmup_iterations=0,
            measured_iterations=1,
        )

    assert model.inference_calls == 1
    assert len(result.latency_ms) == 1


@pytest.mark.parametrize(
    "warmup_iterations",
    [-1, -10],
)
def test_benchmark_rejects_negative_warmup_iterations(
    warmup_iterations: int,
) -> None:
    with pytest.raises(
        ValueError,
        match="warmup_iterations must be at least 0",
    ):
        benchmark_model(
            FakeModel(),
            _make_inputs(),
            warmup_iterations=warmup_iterations,
        )


@pytest.mark.parametrize(
    "measured_iterations",
    [0, -1],
)
def test_benchmark_rejects_invalid_measured_iterations(
    measured_iterations: int,
) -> None:
    with pytest.raises(
        ValueError,
        match="measured_iterations must be at least 1",
    ):
        benchmark_model(
            FakeModel(),
            _make_inputs(),
            measured_iterations=measured_iterations,
        )


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("warmup_iterations", 1.5),
        ("warmup_iterations", True),
        ("measured_iterations", 1.5),
        ("measured_iterations", True),
    ],
)
def test_benchmark_rejects_non_integer_iteration_counts(
    name: str,
    value: object,
) -> None:
    kwargs = {name: value}

    with pytest.raises(TypeError, match=f"{name} must be an integer"):
        benchmark_model(
            FakeModel(),
            _make_inputs(),
            **kwargs,  # type: ignore[arg-type]
        )


def test_benchmark_rejects_empty_batch() -> None:
    inputs = BenchmarkInputs(
        input_ids=torch.empty((0, 4), dtype=torch.long),
        attention_mask=torch.empty((0, 4), dtype=torch.long),
    )

    with pytest.raises(
        ValueError,
        match="Input batch size must be greater than zero",
    ):
        benchmark_model(FakeModel(), inputs)


def test_benchmark_rejects_mismatched_input_shapes() -> None:
    inputs = BenchmarkInputs(
        input_ids=torch.ones((2, 4), dtype=torch.long),
        attention_mask=torch.ones((1, 4), dtype=torch.long),
    )

    with pytest.raises(
        ValueError,
        match="must have identical shapes",
    ):
        benchmark_model(FakeModel(), inputs)


def test_benchmark_rejects_non_cpu_inputs() -> None:
    inputs = BenchmarkInputs(
        input_ids=torch.empty(
            (1, 4),
            dtype=torch.long,
            device="meta",
        ),
        attention_mask=torch.empty(
            (1, 4),
            dtype=torch.long,
            device="meta",
        ),
    )

    with pytest.raises(
        ValueError,
        match="input_ids must be on the CPU",
    ):
        benchmark_model(FakeModel(), inputs)