"""Export helpers for DALMATIAN checkpoints.

Target formats (in order): pth -> safetensors -> ONNX -> TensorRT FP16 -> FP32.
TensorRT is mandatory for production deploy but the compile step happens via
`trtexec` externally; this module only prepares the inputs and verifies the
resulting files. We intentionally refuse to fake any step with random weights.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ExportPaths:
    pth: Path
    safetensors: Path
    onnx: Path
    trt_fp16: Path
    trt_fp32: Path

    @classmethod
    def from_root(cls, root: str | Path, stem: str = "dalmatian") -> "ExportPaths":
        base = Path(root)
        return cls(
            pth=base / f"{stem}.pth",
            safetensors=base / f"{stem}.safetensors",
            onnx=base / f"{stem}.onnx",
            trt_fp16=base / f"{stem}.fp16.plan",
            trt_fp32=base / f"{stem}.fp32.plan",
        )


def pth_to_safetensors(source: Path, target: Path) -> Path:
    if not source.exists():
        raise FileNotFoundError(f"Source checkpoint missing: {source}")
    try:
        import torch
        from safetensors.torch import save_file
    except ImportError as exc:
        raise RuntimeError("torch + safetensors required for export") from exc
    payload = torch.load(source, map_location="cpu", weights_only=False)
    tensors = payload.get("backbone") if isinstance(payload, dict) else payload
    target.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, target.as_posix())
    return target


def export_onnx(
    model,
    dummy_inputs: tuple,
    target: Path,
    input_names: list[str],
    output_names: list[str],
    opset: int = 17,
) -> Path:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("torch required for ONNX export") from exc
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy_inputs,
        target.as_posix(),
        input_names=input_names,
        output_names=output_names,
        opset_version=opset,
        dynamic_axes={name: {0: "batch"} for name in input_names + output_names},
    )
    return target


def onnx_to_tensorrt(
    onnx_path: Path,
    target: Path,
    precision: str = "fp16",
    trtexec: str = "trtexec",
) -> Path:
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX source missing: {onnx_path}")
    if precision not in ("fp16", "fp32"):
        raise ValueError(f"Unsupported precision: {precision}")
    target.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        trtexec,
        f"--onnx={onnx_path.as_posix()}",
        f"--saveEngine={target.as_posix()}",
    ]
    if precision == "fp16":
        cmd.append("--fp16")
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"trtexec failed ({precision}): {result.stderr.strip()[:500]}"
        )
    return target
