"""Cross-Modal Adaptive Gating for SAM3 decoder projections."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .lora import adapt_attention


class CMAGLinear(nn.Module):
    """Scale a low-rank residual using a scalar gate for each input token."""

    def __init__(self, original_linear, rank=16, alpha=16):
        super().__init__()
        self.scaling = alpha / rank
        self.weight = original_linear.weight
        self.bias = original_linear.bias
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)

        out_dim, in_dim = self.weight.shape
        self.lora_A = nn.Parameter(self.weight.new_empty(rank, in_dim))
        self.lora_B = nn.Parameter(self.weight.new_zeros(out_dim, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        options = {"device": self.weight.device, "dtype": self.weight.dtype}
        self.gate_mlp = nn.Sequential(
            nn.Linear(in_dim, rank, **options),
            nn.ReLU(),
            nn.Linear(rank, 1, **options),
        )
        nn.init.zeros_(self.gate_mlp[2].weight)
        nn.init.zeros_(self.gate_mlp[2].bias)

    def forward(self, x):
        base = F.linear(x, self.weight, self.bias)
        gate = torch.tanh(self.gate_mlp(x))
        update = (x @ self.lora_A.T @ self.lora_B.T) * self.scaling
        return base + update * (1.0 + gate)


def _adapt_decoder_layers(module, rank, prefix):
    for name, child in module.named_children():
        path = f"{prefix}.{name}"
        if isinstance(child, nn.MultiheadAttention):
            adapt_attention(child, rank)
        elif isinstance(child, nn.Linear):
            in_head = any(key in path for key in ("bbox_embed", "class_embed", "dot_prod_scoring"))
            if name in ("linear1", "linear2") or in_head:
                setattr(module, name, CMAGLinear(child, rank))
        else:
            _adapt_decoder_layers(child, rank, path)


def adapt_decoder(model, rank):
    _adapt_decoder_layers(model.transformer.decoder, rank, "decoder")
    if getattr(model, "class_embed", None) is not None:
        _adapt_decoder_layers(model, rank, "top_level")
    elif getattr(model, "dot_prod_scoring", None) is not None:
        _adapt_decoder_layers(model.dot_prod_scoring, rank, "dot_prod")
