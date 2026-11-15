from __future__ import annotations

import torch


def fuse_mmp(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    return torch.cat((first + second, torch.abs(first - second), first * second), dim=-1)


def fuse_sub(
    core: torch.Tensor, first_substituent: torch.Tensor, second_substituent: torch.Tensor
) -> torch.Tensor:
    return torch.cat(
        (
            core,
            first_substituent + second_substituent,
            torch.abs(first_substituent - second_substituent),
            first_substituent * second_substituent,
        ),
        dim=-1,
    )
