"""CPU-safe TensorRT and NVIDIA GPU environment inspection."""

from __future__ import annotations

import os
import platform
import re
import subprocess
import threading
import time
from pathlib import Path
from dataclasses import dataclass

_TENSORRT_VERSION_PATTERN = re.compile(
    r"TensorRT(?:\s+version)?\s*:?\s*"
    r"(?P<version>\d+(?:\.\d+)+)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class NvidiaGPUInfo:
    """Observed identity information for one NVIDIA GPU."""

    index: int
    name: str
    compute_capability: str


@dataclass(frozen=True)
class TensorRTEnvironmentInfo:
    """Observed local or container TensorRT execution environment."""

    operating_system: str
    operating_system_release: str
    machine: str
    python_version: str
    trtexec_path: str | None
    trtexec_version_output: str | None
    nvidia_smi_path: str | None
    nvidia_driver_version: str | None
    gpus: tuple[NvidiaGPUInfo, ...]
    cuda_version: str | None
    tensorrt_version: str | None
    container_image: str | None
    container_digest: str | None


_COMMAND_TIMEOUT = 10.0
_OUTPUT_LIMIT = 64 * 1024  # Per stream; both buffers are bounded.


def _trusted_executable(name: str, trusted_bin_dirs: tuple[str | Path, ...]) -> Path | None:
    """Do not search ambient PATH. Directories must be operator-reviewed."""
    if name not in {"trtexec", "nvidia-smi"}:
        raise ValueError("unsupported diagnostic executable")
    filename = name + (".exe" if os.name == "nt" else "")
    for entry in trusted_bin_dirs:
        directory = Path(entry)
        if not directory.is_absolute():
            raise ValueError("trusted binary directories must be absolute")
        directory = directory.resolve(strict=True)
        if not directory.is_dir():
            raise ValueError("trusted binary directory is not a directory")
        candidate = directory / filename
        try:
            resolved = candidate.resolve(strict=True)
        except FileNotFoundError:
            continue
        if resolved.parent == directory and resolved.is_file():
            return resolved
    return None


def _run_command(
    command: tuple[str, ...],
) -> subprocess.CompletedProcess[str] | None:
    """Bound captured bytes and elapsed waiting; never return partial output.

    Only fixed calls from inspect_tensorrt_environment are supported. This is
    not a sandbox or a process-tree containment mechanism.
    """
    executable = Path(command[0])
    tool = executable.stem.lower() if os.name == "nt" else executable.name
    allowed = {
        "trtexec": ("--version",),
        "nvidia-smi": ("--query-gpu=index,name,driver_version,compute_cap",
                       "--format=csv,noheader,nounits"),
    }
    if not executable.is_absolute() or allowed.get(tool) != command[1:]:
        raise ValueError("diagnostic command outside fixed policy")
    # No ambient credentials or arbitrary project environment in the child.
    env = {"PATH": str(executable.parent)}
    if os.name == "nt":
        for key in ("SystemRoot", "WINDIR"):
            value = os.environ.get(key)
            if value:
                env[key] = value
    try:
        process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL, shell=False, cwd=executable.parent,
            env=env,
        )
    except OSError:
        return None
    buffers = [bytearray(), bytearray()]
    failed = threading.Event()

    def drain(stream, buffer: bytearray) -> None:
        try:
            with stream:
                while True:
                    chunk = stream.read1(4096)
                    if not chunk:
                        return
                    if len(buffer) + len(chunk) > _OUTPUT_LIMIT:
                        failed.set()
                        return
                    buffer.extend(chunk)
        except (OSError, ValueError):
            failed.set()

    workers = [threading.Thread(target=drain, args=(stream, buffer), daemon=True)
               for stream, buffer in zip((process.stdout, process.stderr), buffers)]
    deadline = time.monotonic() + _COMMAND_TIMEOUT
    try:
        for worker in workers:
            worker.start()
        while process.poll() is None and not failed.is_set():
            if time.monotonic() >= deadline:
                failed.set()
                break
            time.sleep(0.01)
        if failed.is_set():
            return None
        for worker in workers:
            worker.join(max(0.0, deadline - time.monotonic()))
        if failed.is_set() or any(worker.is_alive() for worker in workers):
            return None
        if process.returncode != 0:
            return None
        try:
            out, err = (bytes(buffer).decode("utf-8", errors="strict") for buffer in buffers)
        except UnicodeError:
            return None
        return subprocess.CompletedProcess(command, 0, out, err)
    finally:
        if process.poll() is None:
            try:
                process.kill()
                process.wait(timeout=1.0)
            except (OSError, subprocess.SubprocessError):
                pass
        # A descendant retaining a pipe can delay a daemon reader; do not
        # block indefinitely joining it. Only trusted diagnostics are allowed.


def _combined_command_output(
    result: subprocess.CompletedProcess[str] | None,
) -> str | None:
    if result is None or result.returncode != 0:
        return None
    return "\n".join(value.strip() for value in (result.stdout, result.stderr)
                     if value.strip()) or None


def _version_value(value: str | None) -> str | None:
    if value is None or re.fullmatch(r"[0-9]{1,5}(?:\.[0-9]{1,5}){1,3}", value) is None:
        return None
    return value


def _parse_tensorrt_version(
    output: str | None,
) -> str | None:
    if output is None:
        return None

    match = _TENSORRT_VERSION_PATTERN.search(output)

    if match is None:
        return None

    return _version_value(match.group("version"))


def _parse_nvidia_smi_output(
    output: str | None,
) -> tuple[
    tuple[NvidiaGPUInfo, ...],
    str | None,
]:
    if output is None:
        return (), None

    gpus: list[NvidiaGPUInfo] = []
    driver_version: str | None = None

    for line in output.splitlines():
        stripped_line = line.strip()

        if not stripped_line:
            continue

        fields = tuple(
            field.strip()
            for field in stripped_line.split(",")
        )

        if len(fields) != 4:
            continue

        index_text, name, current_driver_version, compute_capability = fields

        try:
            index = int(index_text)
        except ValueError:
            continue

        if (index < 0 or re.fullmatch(r"[A-Za-z0-9 ._()/-]{1,100}", name) is None
                or _version_value(current_driver_version) is None
                or _version_value(compute_capability) is None):
            continue

        if driver_version is None:
            driver_version = current_driver_version

        gpus.append(
            NvidiaGPUInfo(
                index=index,
                name=name,
                compute_capability=compute_capability,
            )
        )

    return tuple(gpus), driver_version


def inspect_tensorrt_environment(
    *, trusted_bin_dirs: tuple[str | Path, ...] = (),
) -> TensorRTEnvironmentInfo:
    """Return bounded diagnostics; execute only in explicitly trusted directories.

    Executable path fields contain basenames only; container identity and raw
    command output are deliberately withheld from this public-edition interface.
    Review returned metadata before publication.
    """
    trtexec_path = _trusted_executable("trtexec", trusted_bin_dirs)
    trtexec_version_output: str | None = None

    if trtexec_path is not None:
        trtexec_result = _run_command(
            (
                str(trtexec_path),
                "--version",
            )
        )
        trtexec_version_output = _combined_command_output(
            trtexec_result
        )

    nvidia_smi_path = _trusted_executable("nvidia-smi", trusted_bin_dirs)
    gpus: tuple[NvidiaGPUInfo, ...] = ()
    nvidia_driver_version: str | None = None

    if nvidia_smi_path is not None:
        nvidia_smi_result = _run_command(
            (
                str(nvidia_smi_path),
                "--query-gpu=index,name,driver_version,compute_cap",
                "--format=csv,noheader,nounits",
            )
        )

        if (
            nvidia_smi_result is not None
            and nvidia_smi_result.returncode == 0
        ):
            gpus, nvidia_driver_version = _parse_nvidia_smi_output(
                nvidia_smi_result.stdout
            )

    observed_tensorrt_version = _parse_tensorrt_version(
        trtexec_version_output
    )

    return TensorRTEnvironmentInfo(
        operating_system=platform.system(),
        operating_system_release=platform.release(),
        machine=platform.machine(),
        python_version=platform.python_version(),
        trtexec_path=trtexec_path.name if trtexec_path is not None else None,
        trtexec_version_output=(f"TensorRT version {observed_tensorrt_version}"
                                if observed_tensorrt_version else None),
        nvidia_smi_path=nvidia_smi_path.name if nvidia_smi_path is not None else None,
        nvidia_driver_version=nvidia_driver_version,
        gpus=gpus,
        cuda_version=_version_value(os.environ.get("CUDA_VERSION")),
        tensorrt_version=(
            observed_tensorrt_version
            or _version_value(os.environ.get("TENSORRT_VERSION"))
        ),
        container_image=None,
        container_digest=None,
    )