"""Tests for CPU-safe TensorRT environment inspection."""

from __future__ import annotations

import platform
import os
import subprocess
from dataclasses import FrozenInstanceError

import pytest

from inference_lab import tensorrt_environment as env

from inference_lab.tensorrt_environment import (
    NvidiaGPUInfo,
    TensorRTEnvironmentInfo,
    inspect_tensorrt_environment,
)


def _clear_optional_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "CUDA_VERSION",
        "TENSORRT_VERSION",
        "TENSORRT_CONTAINER_IMAGE",
        "TENSORRT_CONTAINER_DIGEST",
    ):
        monkeypatch.delenv(name, raising=False)


def test_environment_models_are_immutable() -> None:
    gpu = NvidiaGPUInfo(
        index=0,
        name="NVIDIA L4",
        compute_capability="8.9",
    )
    environment = TensorRTEnvironmentInfo(
        operating_system="Linux",
        operating_system_release="6.8.0",
        machine="x86_64",
        python_version="3.11.15",
        trtexec_path="/usr/src/tensorrt/bin/trtexec",
        trtexec_version_output="TensorRT version: 11.0.0",
        nvidia_smi_path="/usr/bin/nvidia-smi",
        nvidia_driver_version="555.42.02",
        gpus=(gpu,),
        cuda_version="12.8",
        tensorrt_version="11.0.0",
        container_image="nvcr.io/nvidia/tensorrt:example",
        container_digest="sha256:0123456789abcdef",
    )

    with pytest.raises(FrozenInstanceError):
        gpu.name = "changed"  # type: ignore[misc]

    with pytest.raises(FrozenInstanceError):
        environment.python_version = "changed"  # type: ignore[misc]


def _mock_platform(monkeypatch):
    for name, value in (("system", "Linux"), ("release", "6.8.0"),
                        ("machine", "x86_64"), ("python_version", "3.11.15")):
        monkeypatch.setattr(platform, name, lambda value=value: value)


def _fixture_tools(tmp_path):
    suffix = ".exe" if os.name == "nt" else ""
    paths = tuple(tmp_path / (name + suffix) for name in ("trtexec", "nvidia-smi"))
    for path in paths:
        path.write_bytes(b"synthetic; never execute")
    return paths


def test_inspection_degrades_cleanly_without_gpu_tools(monkeypatch):
    _clear_optional_environment(monkeypatch)
    _mock_platform(monkeypatch)
    def fail_if_called(*args, **kwargs):
        raise AssertionError("no diagnostic subprocess expected")
    monkeypatch.setattr(env.subprocess, "Popen", fail_if_called)
    assert inspect_tensorrt_environment() == TensorRTEnvironmentInfo(
        "Linux", "6.8.0", "x86_64", "3.11.15", None, None, None,
        None, (), None, None, None, None,
    )


def test_inspection_records_available_gpu_and_tensorrt_environment(monkeypatch, tmp_path):
    _clear_optional_environment(monkeypatch)
    _mock_platform(monkeypatch)
    monkeypatch.setenv("TENSORRT_VERSION", "99.99.99")
    monkeypatch.setenv("CUDA_VERSION", "12.8")
    monkeypatch.setenv("TENSORRT_CONTAINER_IMAGE", "private-fixture")
    monkeypatch.setenv("TENSORRT_CONTAINER_DIGEST", "private-fixture")
    trtexec, smi = _fixture_tools(tmp_path)
    commands_seen = []
    def fake_run(command):
        commands_seen.append(command)
        if command[0] == str(trtexec):
            return subprocess.CompletedProcess(command, 0, "TensorRT version: 11.0.0\nPRIVATE_FIXTURE", "")
        if command[0] == str(smi):
            return subprocess.CompletedProcess(command, 0, "0, NVIDIA L4, 555.42.02, 8.9\n", "")
        raise AssertionError("unexpected command")
    monkeypatch.setattr(env, "_run_command", fake_run)
    actual = inspect_tensorrt_environment(trusted_bin_dirs=(tmp_path,))
    assert actual == TensorRTEnvironmentInfo(
        "Linux", "6.8.0", "x86_64", "3.11.15", trtexec.name,
        "TensorRT version 11.0.0", smi.name, "555.42.02",
        (NvidiaGPUInfo(0, "NVIDIA L4", "8.9"),), "12.8", "11.0.0", None, None,
    )
    assert commands_seen == [
        (str(trtexec), "--version"),
        (str(smi), "--query-gpu=index,name,driver_version,compute_cap", "--format=csv,noheader,nounits"),
    ]
    assert str(tmp_path) not in repr(actual) and "PRIVATE_FIXTURE" not in repr(actual)


def test_inspection_uses_environment_tensorrt_version_when_trtexec_absent(monkeypatch):
    _clear_optional_environment(monkeypatch)
    monkeypatch.setenv("TENSORRT_VERSION", "11.1.0")
    actual = inspect_tensorrt_environment()
    assert actual.trtexec_path is None
    assert actual.trtexec_version_output is None
    assert actual.tensorrt_version == "11.1.0"


def test_inspection_degrades_cleanly_when_discovered_tools_cannot_execute(monkeypatch, tmp_path):
    _clear_optional_environment(monkeypatch)
    trtexec, smi = _fixture_tools(tmp_path)
    def fail_launch(*args, **kwargs):
        raise OSError("synthetic launch failure")
    monkeypatch.setattr(env.subprocess, "Popen", fail_launch)
    actual = inspect_tensorrt_environment(trusted_bin_dirs=(tmp_path,))
    assert actual.trtexec_path == trtexec.name
    assert actual.trtexec_version_output is None
    assert actual.tensorrt_version is None
    assert actual.nvidia_smi_path == smi.name
    assert actual.nvidia_driver_version is None
    assert actual.gpus == ()
