"""Native 2 km DualScale-FireNet architecture and masked training loss."""

from math import gcd

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class Residual(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(width, width, 3, padding=1, bias=False),
                                    nn.GroupNorm(gcd(8, width), width), nn.SiLU(),
                                    nn.Conv2d(width, width, 3, padding=1, bias=False),
                                    nn.GroupNorm(gcd(8, width), width))

    def forward(self, features: Tensor) -> Tensor:
        return F.silu(features + self.layers(features))


def stage(in_channels: int, width: int, stride: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(in_channels, width, 3, stride, 1, bias=False),
                         nn.GroupNorm(gcd(8, width), width), nn.SiLU(), Residual(width))


class Fusion(nn.Module):
    def __init__(self, fine_width: int, coarse_width: int, mode: str = "gated") -> None:
        super().__init__()
        self.mode = mode
        if mode == "gated":
            self.gate = nn.Conv2d(coarse_width, fine_width, 1)
        elif mode == "film":
            self.affine = nn.Conv2d(coarse_width, 2 * fine_width, 1)
            nn.init.zeros_(self.affine.weight)
            nn.init.zeros_(self.affine.bias)
        elif mode != "concat":
            raise ValueError("fusion must be gated, concat or film")
        self.mix = nn.Sequential(nn.Conv2d(fine_width + coarse_width, fine_width, 1, bias=False),
                                 nn.GroupNorm(gcd(8, fine_width), fine_width), nn.SiLU())

    def forward(self, fine: Tensor, coarse: Tensor) -> Tensor:
        controlled = fine
        if self.mode == "gated":
            controlled = fine * torch.sigmoid(self.gate(coarse))
        elif self.mode == "film":
            delta, bias = self.affine(coarse).chunk(2, dim=1)
            controlled = fine * (1 + delta) + bias
        return self.mix(torch.cat((controlled, coarse), dim=1))


def upsample_cat(features: Tensor, skip: Tensor) -> Tensor:
    up = F.interpolate(features, size=skip.shape[-2:], mode="bilinear", align_corners=False)
    return torch.cat((up, skip), dim=1)


class WindowAttention(nn.Module):
    def __init__(self, width: int, window: int = 8, heads: int = 4) -> None:
        super().__init__()
        self.window = window
        self.heads = heads
        self.scale = (width // heads) ** -0.5
        self.qkv = nn.Linear(width, 3 * width)
        self.projection = nn.Linear(width, width)
        self.relative_position_bias = nn.Parameter(torch.empty((2 * window - 1) ** 2, heads))
        nn.init.trunc_normal_(self.relative_position_bias, std=.02)
        coordinates = torch.stack(torch.meshgrid(torch.arange(window), torch.arange(window), indexing="ij"))
        coordinates = coordinates.flatten(1)
        relative = coordinates[:, :, None] - coordinates[:, None, :]
        relative = relative.permute(1, 2, 0).contiguous()
        relative[:, :, 0] += window - 1
        relative[:, :, 1] += window - 1
        relative[:, :, 0] *= 2 * window - 1
        self.register_buffer("relative_position_index", relative.sum(-1), persistent=False)

    def forward(self, features: Tensor, mask: Tensor) -> Tensor:
        batch, count, tokens, width = features.shape
        qkv = self.qkv(features).reshape(batch, count, tokens, 3, self.heads, width // self.heads)
        query, key, value = qkv.permute(3, 0, 1, 4, 2, 5).unbind(0)
        attention = (query * self.scale) @ key.transpose(-2, -1)
        index = self.relative_position_index.reshape(-1)
        bias = self.relative_position_bias[index].reshape(tokens, tokens, self.heads).permute(2, 0, 1)
        attention = (attention + bias[None, None] + mask[:, :, None]).softmax(dim=-1)
        output = (attention @ value).transpose(2, 3).reshape(batch, count, tokens, width)
        return self.projection(output)


class WindowBlock(nn.Module):
    def __init__(self, width: int, shift: int = 0) -> None:
        super().__init__()
        self.window = 8
        self.shift = shift
        self.norm1 = nn.LayerNorm(width)
        self.attention = WindowAttention(width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))

    def partition(self, features: Tensor) -> Tensor:
        batch, height, width, channels = features.shape
        window = self.window
        return features.reshape(batch, height // window, window, width // window, window, channels).permute(
            0, 1, 3, 2, 4, 5).reshape(batch, -1, window * window, channels)

    def forward(self, features: Tensor) -> Tensor:
        batch, channels, height, width = features.shape
        window = self.window
        padded_height = -(-height // window) * window
        padded_width = -(-width // window) * window
        x = features.permute(0, 2, 3, 1)
        x = F.pad(x, (0, 0, 0, padded_width - width, 0, padded_height - height))
        valid = torch.ones(1, padded_height, padded_width, 1, dtype=torch.bool, device=x.device)
        valid[:, height:] = False
        valid[:, :, width:] = False
        if self.shift:
            x = torch.roll(x, (-self.shift, -self.shift), (1, 2))
            valid = torch.roll(valid, (-self.shift, -self.shift), (1, 2))
        windows = self.partition(x)
        valid_windows = self.partition(valid.float()).squeeze(-1).bool()
        count = windows.shape[1]
        mask = x.new_zeros(1, count, window * window, window * window)
        if self.shift:
            regions = torch.zeros(1, padded_height, padded_width, 1, dtype=torch.long, device=x.device)
            rows = (slice(0, -window), slice(-window, -self.shift), slice(-self.shift, None))
            columns = (slice(0, -window), slice(-window, -self.shift), slice(-self.shift, None))
            label = 0
            for row in rows:
                for column in columns:
                    regions[:, row, column] = label
                    label += 1
            region_windows = self.partition(regions.float()).squeeze(-1)
            mask.masked_fill_((region_windows.unsqueeze(-1) - region_windows.unsqueeze(-2)) != 0, -100.)
        mask.masked_fill_(~valid_windows.unsqueeze(-2), -100.)
        attended = windows + self.attention(self.norm1(windows), mask)
        attended = attended + self.mlp(self.norm2(attended))
        attended = attended * valid_windows.unsqueeze(-1)
        x = attended.reshape(batch, padded_height // window, padded_width // window,
                             window, window, channels).permute(0, 1, 3, 2, 4, 5).reshape(
                                 batch, padded_height, padded_width, channels)
        if self.shift:
            x = torch.roll(x, (self.shift, self.shift), (1, 2))
        return x[:, :height, :width].permute(0, 3, 1, 2).contiguous()


class SwinHybrid(nn.Module):
    """Lightweight Swin-style hybrid bottleneck, not a reproduction of the Swin paper."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([WindowBlock(width), WindowBlock(width, shift=4)])

    def forward(self, features: Tensor) -> Tensor:
        for block in self.blocks:
            features = block(features)
        return features


class DualScaleFireNet(nn.Module):
    """Fuse two scales, optionally adding a Swin-style hybrid bottleneck at depth=3."""

    def __init__(self, fine_channels: int = 13, coarse_channels: int = 6,
                 fine_stride: int = 1, *, depth: int = 3, width_scale: float = 1.0,
                 fusion: str = "gated", swin: bool = False) -> None:
        super().__init__()
        if fine_stride not in (1, 2):
            raise ValueError("The fine grid stride must be 1 (2 km) or 2 (1 km)")
        if depth not in (2, 3, 4):
            raise ValueError("depth must be 2, 3 or 4")
        if width_scale not in (0.5, 1.0, 2.0):
            raise ValueError("width_scale must be 0.5, 1 or 2")
        if swin and depth != 3:
            raise ValueError("swin requires depth=3")
        self.fine_stride = fine_stride
        self.depth = depth
        f2, f4, f8, c4, c8 = (int(w * width_scale) for w in (32, 64, 128, 24, 48))
        self.fine2 = stage(fine_channels, f2, fine_stride)
        self.fine4 = stage(f2, f4, 2)
        if depth >= 3:
            self.fine8 = stage(f4, f8, 2)
        if depth == 4:
            self.fine16 = stage(f8, f8, 2)
        self.coarse4 = stage(coarse_channels, c4, 1)
        if depth >= 3:
            self.coarse8 = stage(c4, c8, 2)
        self.fuse4 = Fusion(f4, c4, fusion)
        if depth >= 3:
            self.fuse8 = Fusion(f8, c8, fusion)
            if depth == 4:
                self.decode8 = stage(2 * f8, f8, 1)
            self.decode4 = stage(f8 + f4, f4, 1)
        self.decode2 = stage(f4 + f2, f2, 1)
        self.logits = nn.Conv2d(f2, 1, 1)
        self.swin = SwinHybrid(f8) if swin else None

    def forward(self, fine: Tensor, coarse: Tensor) -> Tensor:
        scale = 2 * self.fine_stride
        if (fine.ndim != 4 or coarse.ndim != 4 or fine.shape[0] != coarse.shape[0]
            or fine.shape[-2:] != (scale * coarse.shape[-2], scale * coarse.shape[-1])):
            raise ValueError("Inputs must share a batch and nested 2 km/4 km footprints")
        fine2 = self.fine2(fine)
        coarse4 = self.coarse4(coarse)
        fine4 = self.fuse4(self.fine4(fine2), coarse4)
        decoded4 = fine4
        if self.depth >= 3:
            fine8 = self.fuse8(self.fine8(fine4), self.coarse8(coarse4))
            if self.swin is not None:
                fine8 = self.swin(fine8)
            decoded8 = fine8
            if self.depth == 4:
                decoded8 = self.decode8(upsample_cat(self.fine16(fine8), fine8))
            decoded4 = self.decode4(upsample_cat(decoded8, fine4))
        return self.logits(self.decode2(upsample_cat(decoded4, fine2)))


def masked_focal_loss(logits: Tensor, labels: Tensor, hard_background: Tensor | None = None,
                      *, gamma: float = 2.0, hard_weight: float = 2.0,
                      pixel_weights: Tensor | None = None) -> Tensor:
    """Compute masked focal loss with optional finite, nonnegative per-pixel weights."""
    if pixel_weights is not None and pixel_weights.shape != logits.shape:
        raise ValueError("Pixel weights must match the logits")
    if labels.shape != logits.shape or (hard_background is not None and hard_background.shape != logits.shape):
        raise ValueError("Fire, background and validity masks must match the logits")
    valid = (labels == 0) | (labels == 1)
    safe_logits = torch.where(valid, logits, 0.0).float()
    target = (labels == 1).float()
    cross_entropy = F.binary_cross_entropy_with_logits(safe_logits, target, reduction="none")
    weight = valid.float()
    if hard_background is not None:
        weight = torch.where((labels == 0) & hard_background.bool(), hard_weight, weight)
    if pixel_weights is not None:
        weight = weight * pixel_weights
    focal = (1 - torch.exp(-cross_entropy)).pow(gamma) * cross_entropy
    return (focal * weight).sum() / weight.sum().clamp_min(1)
