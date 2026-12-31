"""Device selection and environment reporting shared by the GPU scripts."""
from __future__ import annotations

import warnings
from typing import Any, Dict

import torch


def pick_device(name: str = "auto") -> torch.device:
    """``auto`` chooses the GPU when one is usable, otherwise the CPU (with a warning)."""
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        warnings.warn("no CUDA device is available; running on the CPU, which is only practical for tiny tests")
        return torch.device("cpu")
    return torch.device(name)


def environment(device: torch.device) -> Dict[str, Any]:
    env: Dict[str, Any] = {"torch": torch.__version__, "device": str(device)}
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        env.update(
            gpu=props.name,
            vram_gb=round(props.total_memory / 2**30, 1),
            capability=f"{props.major}.{props.minor}",
            cuda=torch.version.cuda,
        )
    return env


# Raised when the card runs out of memory (the name moved to the top-level namespace in recent releases).
OutOfMemoryError = getattr(torch, "OutOfMemoryError", None) or torch.cuda.OutOfMemoryError
