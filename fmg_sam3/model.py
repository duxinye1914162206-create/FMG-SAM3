"""Assemble the FMG-SAM3 image model and restore its trainable parameters."""

from pathlib import Path

import torch
from torch import nn

from .cmag import adapt_decoder
from .lora import adapt_text
from .vision import adapt_vision


def adapt_sam3(model, rank=16):
    """Attach the adapters in place to a fresh SAM3 image model."""
    if not isinstance(rank, int) or rank <= 0:
        raise ValueError("rank must be a positive integer")
    for name, module in model.backbone.named_modules():
        if "text" in name.lower() or "lang" in name.lower():
            continue
        if isinstance(getattr(module, "blocks", None), nn.ModuleList) and hasattr(module, "patch_embed"):
            vit = module
            break
    else:
        raise ValueError("Could not find the SAM3 image transformer in the backbone")
    if hasattr(vit, "moe_feb"):
        raise ValueError("This SAM3 model already has FMG-SAM3 adapters")

    device = vit.patch_embed.proj.weight.device
    model.requires_grad_(False)
    adapt_vision(vit, rank)
    adapt_text(model.backbone, rank)
    adapt_decoder(model, rank)
    # Grounding in the medical training path uses externally selected queries.
    model.back_convert = lambda targets: None
    model._compute_matching = lambda out, targets: None
    return model.to(device).train(model.training)


def load_adapter_weights(model, path):
    """Load the flat trainable-parameter dictionary saved by the training entry point."""
    weights = torch.load(path, map_location="cpu", weights_only=True)
    params = {name: value for name, value in model.named_parameters() if value.requires_grad}
    if not isinstance(weights, dict) or not params:
        raise ValueError("Expected a dictionary of FMG-SAM3 adapter tensors and an adapted model")
    missing = sorted(params.keys() - weights.keys())
    unexpected = sorted(weights.keys() - params.keys())
    if missing or unexpected:
        raise ValueError(f"Adapter keys do not match this model. Missing: {missing}; unexpected: {unexpected}")
    for name, param in params.items():
        value = weights[name]
        if not isinstance(value, torch.Tensor) or value.shape != param.shape:
            raise ValueError(f"Expected adapter tensor {name} with shape {tuple(param.shape)}")
    with torch.no_grad():
        for name, param in params.items():
            param.copy_(weights[name])
    return model


def build_fmg_sam3(checkpoint_path, *, adapter_path=None, bpe_path=None, device="cuda", rank=16):
    """Build the image model from the local SAM3 base checkpoint, in evaluation mode."""
    from sam3.model_builder import build_sam3_image_model

    checkpoint = Path(checkpoint_path)
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    target = torch.device(device)
    if target.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Building the pinned SAM3 image backbone requires an available CUDA GPU")
    # SAM3 builds its positional cache on the current CUDA device.
    with torch.cuda.device(target):
        base = build_sam3_image_model(
            checkpoint_path=str(checkpoint),
            bpe_path=str(bpe_path) if bpe_path is not None else None,
            device="cuda",
            eval_mode=True,
            enable_segmentation=True,
            load_from_HF=False,
        )
        model = adapt_sam3(base, rank)
    if adapter_path is not None:
        load_adapter_weights(model, adapter_path)
    return model.eval()
