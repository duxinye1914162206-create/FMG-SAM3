"""FMG-SAM3 frequency modulation and feature fusion for the SAM3 vision encoder."""

import math
from types import MethodType

import torch
import torch.nn as nn

from .lora import FusedQKVVanillaLoRA


class FreqFiT(nn.Module):
    """Apply a channel-wise complex gain shared across spatial frequencies."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.freq_filter = nn.Parameter(torch.randn(1, 1, 1, dim, 2) * 0.02)
        self.alpha = nn.Parameter(torch.zeros(1))
        self.beta = nn.Parameter(torch.zeros(1, 1, 1, dim))
        nn.init.normal_(self.freq_filter[..., 0], mean=1.0, std=0.02)
        nn.init.normal_(self.freq_filter[..., 1], mean=0.0, std=0.02)

    def forward(self, x):
        if x.ndim == 3:
            batch, length, channels = x.shape
            # A sequence may start with a class token before the square patch grid.
            prefix = 0 if math.isqrt(length) ** 2 == length else 1
            height = width = math.isqrt(length - prefix)
            spatial = x[:, prefix:, :].reshape(batch, height, width, channels)
        else:
            _, height, width, _ = x.shape
            spatial = x

        spectrum = torch.fft.rfft2(spatial.float(), dim=(1, 2), norm="ortho")
        gain = torch.view_as_complex(self.freq_filter)
        modulated = torch.fft.irfft2(
            spectrum * gain, s=(height, width), dim=(1, 2), norm="ortho"
        ).to(x.dtype)
        output = spatial + self.alpha * modulated + self.beta
        if x.ndim == 3:
            output = output.flatten(1, 2)
            if prefix:
                output = torch.cat([x[:, :1, :], output], dim=1)
        return output


class MoE_FEB(nn.Module):
    """Fuse encoder depths using per-token routing conditioned on the last depth."""

    def __init__(self, dim, num_experts=4, num_scales=4):
        super().__init__()
        self.num_experts = num_experts
        self.num_scales = num_scales
        self.router = nn.Linear(dim, num_experts)
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(dim * num_scales, dim), nn.GELU(), nn.Linear(dim, dim))
            for _ in range(num_experts)
        )
        self.norm = nn.LayerNorm(dim)
        nn.init.zeros_(self.router.weight)
        nn.init.zeros_(self.router.bias)

    def forward(self, features):
        deepest = features[-1]
        combined = torch.cat(features, dim=-1)
        weights = self.router(deepest).softmax(dim=-1)
        mixture = 0
        for index, expert in enumerate(self.experts):
            mixture = mixture + weights[..., index : index + 1] * expert(combined)
        return self.norm(deepest + mixture)


class FreqFiTBlockWrapper(nn.Module):
    def __init__(self, original_block, freq_fit):
        super().__init__()
        self.original_block = original_block
        self.freq_fit = freq_fit

    def forward(self, x, *args, **kwargs):
        return self.freq_fit(self.original_block(x, *args, **kwargs))


def _adapt_qkv(module, rank):
    for name, child in module.named_children():
        if name == "qkv" and isinstance(child, nn.Linear):
            setattr(module, name, FusedQKVVanillaLoRA(child, rank=rank))
        else:
            _adapt_qkv(child, rank)


def adapt_vision(target_vit, rank=16):
    """Attach Q/V LoRA, FreqFiT and MoE-FEB and return the vision feature width."""
    _adapt_qkv(target_vit.blocks, rank)
    dim = target_vit.patch_embed.proj.out_channels
    depth = len(target_vit.blocks)
    indices = getattr(
        target_vit, "full_attn_ids",
        [depth // 4 - 1, depth // 2 - 1, 3 * depth // 4 - 1, depth - 1],
    )
    # Both module paths are present in the original model state dictionary.
    target_vit.freq_fits = nn.ModuleDict({str(i): FreqFiT(dim) for i in indices})
    for i in indices:
        target_vit.blocks[i] = FreqFiTBlockWrapper(target_vit.blocks[i], target_vit.freq_fits[str(i)])
    target_vit.moe_feb = MoE_FEB(dim, num_experts=4, num_scales=len(indices))

    original_forward = target_vit.forward

    def forward_with_fusion(self, x):
        return_intermediates = getattr(self, "return_interm_layers", False)
        self.return_interm_layers = True
        try:
            outputs = original_forward(x)
        finally:
            self.return_interm_layers = return_intermediates
        if len(outputs) == self.moe_feb.num_scales:
            tokens = [feature.flatten(2).transpose(1, 2) for feature in outputs]
            fused = self.moe_feb(tokens)
            outputs[-1] = fused.transpose(1, 2).reshape_as(outputs[-1])
        return outputs if return_intermediates else [outputs[-1]]

    target_vit.forward = MethodType(forward_with_fusion, target_vit)
    return dim
