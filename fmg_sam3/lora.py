"""Query and value adapters shared by the visual and text attention blocks."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize


class FusedQKVVanillaLoRA(nn.Module):
    """Update the query and value thirds of a fused QKV projection."""

    def __init__(self, original_qkv, rank=16, alpha=16):
        super().__init__()
        self.weight = original_qkv.weight
        self.bias = original_qkv.bias
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)
        self.dim = original_qkv.in_features
        self.scaling = alpha / rank
        self.lora_A_q = nn.Parameter(self.weight.new_empty(rank, self.dim))
        self.lora_B_q = nn.Parameter(self.weight.new_zeros(self.dim, rank))
        self.lora_A_v = nn.Parameter(self.weight.new_empty(rank, self.dim))
        self.lora_B_v = nn.Parameter(self.weight.new_zeros(self.dim, rank))
        nn.init.kaiming_uniform_(self.lora_A_q, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.lora_A_v, a=math.sqrt(5))

    def forward(self, x):
        base = F.linear(x, self.weight, self.bias)
        query = (x @ self.lora_A_q.T @ self.lora_B_q.T) * self.scaling
        value = (x @ self.lora_A_v.T @ self.lora_B_v.T) * self.scaling
        return base + torch.cat((query, torch.zeros_like(query), value), dim=-1)


class MHA_QKV_LoRAParametrization(nn.Module):
    """Apply the same two updates to MultiheadAttention.in_proj_weight."""

    def __init__(self, original_weight, rank=16, alpha=16):
        super().__init__()
        dim = original_weight.shape[1]
        self.scaling = alpha / rank
        self.lora_A_q = nn.Parameter(original_weight.new_empty(rank, dim))
        self.lora_B_q = nn.Parameter(original_weight.new_zeros(dim, rank))
        self.lora_A_v = nn.Parameter(original_weight.new_empty(rank, dim))
        self.lora_B_v = nn.Parameter(original_weight.new_zeros(dim, rank))
        nn.init.kaiming_uniform_(self.lora_A_q, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.lora_A_v, a=math.sqrt(5))

    def forward(self, original_weight):
        query = (self.lora_B_q @ self.lora_A_q) * self.scaling
        value = (self.lora_B_v @ self.lora_A_v) * self.scaling
        return original_weight + torch.cat((query, torch.zeros_like(query), value), dim=0)


def adapt_attention(attention, rank):
    attention.requires_grad_(False)
    if attention.in_proj_weight is not None and not parametrize.is_parametrized(
        attention, "in_proj_weight"
    ):
        adapter = MHA_QKV_LoRAParametrization(attention.in_proj_weight, rank)
        parametrize.register_parametrization(attention, "in_proj_weight", adapter)


def _adapt_text_layers(module, rank):
    for name, child in module.named_children():
        if isinstance(child, nn.Linear) and name == "qkv":
            setattr(module, name, FusedQKVVanillaLoRA(child, rank))
        elif isinstance(child, nn.MultiheadAttention):
            adapt_attention(child, rank)
        else:
            _adapt_text_layers(child, rank)


def adapt_text(backbone, rank):
    for name, child in backbone.named_children():
        if "text" in name.lower() or "lang" in name.lower():
            _adapt_text_layers(child, rank)
