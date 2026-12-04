"""Safetensors I/O for MTP heads (and legacy .pth loading)."""
from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def save_mtp_safetensors(state: dict[str, torch.Tensor], path: str | Path,
                         metadata: dict[str, str] | None = None) -> None:
    tensors = {
        key: value.detach().cpu().contiguous()
        for key, value in state.items()
    }
    save_file(tensors, str(path), metadata=metadata or {"format": "pt"})


def load_mtp_state(path: str | Path) -> dict[str, torch.Tensor]:
    path = Path(path)
    if path.suffix == ".safetensors":
        return load_file(str(path), device="cpu")
    return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


def state_dict_for_save(head: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {f"mtp.{key}": value for key, value in head.state_dict().items()}
