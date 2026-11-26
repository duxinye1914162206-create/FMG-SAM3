"""Text-prompted grounding and query selection used by FMG-SAM3."""

import torch


def forward_grounding(model, images, texts):
    """Run one text prompt per preprocessed RGB image. Return SAM3 grounding outputs."""
    from sam3.model.data_misc import FindStage

    if isinstance(texts, str) or images.ndim != 4 or len(texts) != images.shape[0]:
        raise ValueError("Pass a batch of images and a sequence containing one text prompt per image")
    device = images.device
    features = model.backbone.forward_image(images)
    features.update(model.backbone.forward_text(list(texts), device=device))
    indices = torch.arange(images.shape[0], device=device, dtype=torch.long)
    stage = FindStage(
        img_ids=indices, text_ids=indices, input_boxes=None, input_boxes_mask=None,
        input_boxes_label=None, input_points=None, input_points_mask=None,
    )
    return model.forward_grounding(
        backbone_out=features, find_input=stage,
        geometric_prompt=model._get_dummy_prompt(num_prompts=images.shape[0]), find_target=None,
    )


def best_mask_logits(outputs):
    """Select one mask per image using the query and presence probabilities."""
    query = outputs["pred_logits"].sigmoid()
    presence = outputs["presence_logit_dec"].sigmoid().unsqueeze(1)
    best = (query * presence).squeeze(-1).argmax(dim=1)
    indices = torch.arange(len(best), device=best.device)
    return outputs["pred_masks"][indices, best].unsqueeze(1)
