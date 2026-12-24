import torch


def compute_angles(head_dim: int, seq_len: int, theta: float) -> torch.Tensor:
    i = torch.arange(0, head_dim, 2)
    freq = 1 / (theta ** (i / head_dim))
    positions = torch.arange(seq_len).float()
    angles = torch.outer(positions, freq)
    return angles


def apply_rope(x: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    (x1, x2) = x.chunk(2, dim=-1)
    cos = angles.cos()
    sin = angles.sin()
    x1, x2 = x1 * cos - x2 * sin, x1 * sin + x2 * cos
    return torch.cat([x1, x2], dim=-1)
