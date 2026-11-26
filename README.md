# FMG-SAM3

**FMG-SAM3: Parameter-Efficient Adaptation for Text-Prompted Medical Image Segmentation**

This repository contains the FMG-SAM3 model implementation. It adapts the SAM3 image model with frequency-domain modulation in the vision encoder, fusion across encoder depths, and token-wise gating in the decoder. The default LoRA rank is 16.

| Component | Implementation | Operation |
| --- | --- | --- |
| FreqFiT | [vision.py](fmg_sam3/vision.py) | Applies a channel-wise complex gain to Fourier coefficients at four encoder depths. |
| MoE-FEB | [vision.py](fmg_sam3/vision.py) | Uses the deepest feature at each location to weight four experts that combine features from all four depths. |
| CMAG | [cmag.py](fmg_sam3/cmag.py) | Uses the input token of a selected decoder projection to scale its low-rank update. |
| Attention LoRA | [lora.py](fmg_sam3/lora.py) | Adapts query and value projections in visual, text and decoder attention. |

## Installation

The image backbone is provided by Meta's SAM3. The dependency file pins the revision matching the image model used in our implementation. Run these commands from this repository's root on a Linux machine with a CUDA-capable NVIDIA GPU. The pinned backbone initializes positional embeddings on CUDA during construction. [Upstream SAM3 installation instructions](https://github.com/facebookresearch/sam3/tree/11dec2936de97f2857c1f76b66d982d5a001155d#installation)

```bash
conda create -n fmg-sam3 python=3.12 -y
conda activate fmg-sam3
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

Obtain the original SAM3 image checkpoint, `sam3.pt`, from the official release. The SAM3 package supplies the BPE vocabulary. FMG-SAM3 adapter weights are separate from the base checkpoint. This release contains the architecture and model-loading code. [Official SAM3 checkpoint](https://huggingface.co/facebook/sam3)

## Build the model

```python
from fmg_sam3 import build_fmg_sam3

model = build_fmg_sam3("checkpoints/sam3.pt")
print(sum(p.numel() for p in model.parameters() if p.requires_grad))
```

With the pinned backbone and rank 16, the model has 25,659,959 trainable parameters. The call above initializes new adapters. To restore trained behavior, pass a local FMG-SAM3 adapter file through `adapter_path`. The loader expects the flat dictionary of trainable tensors saved by the original training script and checks all keys and shapes before loading. The base checkpoint alone does not reproduce the paper's results.

## Text-prompted inference with a trained adapter

Supply local paths for the two checkpoints and the input image. The example uses the evaluation pipeline's RGB conversion, square resize, normalization and query selection. It produces one binary mask at the original image size.

```python
import torch
from PIL import Image
from torch.nn import functional as F
from torchvision import transforms

from fmg_sam3 import best_mask_logits, build_fmg_sam3, forward_grounding

model = build_fmg_sam3(
    "checkpoints/sam3.pt",
    adapter_path="checkpoints/fmg_sam3_adapter.pth",
)
with Image.open("image.png") as source:
    image = source.convert("RGB")
width, height = image.size
preprocess = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((1008, 1008), antialias=True),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])
images = preprocess(image).unsqueeze(0).cuda()
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    outputs = forward_grounding(model, images, ["polyp"])
    logits = best_mask_logits(outputs).float().cpu()
resized = F.interpolate(logits, (height, width), mode="bilinear", align_corners=False)
mask = (resized[0, 0].sigmoid() > 0.5).to(torch.uint8).mul(255).numpy()
Image.fromarray(mask).save("mask.png")
```

## Acknowledgments

FMG-SAM3 builds on Meta's Segment Anything Model 3. The upstream SAM3 materials are distributed under the [SAM License](licenses/SAM3-LICENSE).
