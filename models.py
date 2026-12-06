"""MicroDual and the neural comparison models."""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "weights"
DPT_METHODS = ("microdual", "supervised_ema", "dino_dpt")
MICRONET_METHODS = ("micronet_unet", "micronet_unetpp")
METHODS = DPT_METHODS + MICRONET_METHODS + ("segformer", "camt")


class SegFormer(nn.Module):
    def __init__(self, k, pretrained):
        super().__init__()
        from transformers import (
            SegformerConfig,
            SegformerForImageClassification,
            SegformerForSemanticSegmentation,
        )

        if pretrained:
            encoder = SegformerForImageClassification.from_pretrained(
                WEIGHTS / "mit_b2", local_files_only=True
            )
            config = encoder.config
            config.num_labels = k
            if config.decoder_hidden_size != 768:
                raise ValueError("Expected the MiT-B2 configuration with decoder width 768")
        else:
            config = SegformerConfig(
                num_labels=k,
                depths=[3, 4, 6, 3],
                hidden_sizes=[64, 128, 320, 512],
                num_attention_heads=[1, 2, 5, 8],
                decoder_hidden_size=768,
            )
        self.network = SegformerForSemanticSegmentation(config)
        if pretrained:
            self.network.segformer.load_state_dict(encoder.segformer.state_dict())

    def forward(self, x):
        return F.interpolate(
            self.network(x).logits, x.shape[-2:], mode="bilinear", align_corners=False
        )


class MicroNet(nn.Module):
    def __init__(self, k, nested, pretrained):
        super().__init__()
        import segmentation_models_pytorch as smp

        architecture = smp.UnetPlusPlus if nested else smp.Unet
        self.network = architecture("efficientnet-b1", encoder_weights=None, classes=k)
        if pretrained:
            state = torch.load(WEIGHTS / "micronet_b1.pth", map_location="cpu", weights_only=True)
            self.network.encoder.load_state_dict(state.get("state_dict", state))

    def forward(self, x):
        h, w = x.shape[-2:]
        padded = F.pad(x, (0, -w % 32, 0, -h % 32), mode="reflect")
        return self.network(padded)[..., :h, :w]


def build(method, k, device, pretrained=True):
    if method in DPT_METHODS:
        sys.path.insert(0, str(ROOT / "vendor/unimatch_v2"))
        from model.semseg.dpt import DPT

        model = DPT("small", k, 64, [48, 96, 192, 384])
        if pretrained:
            state = torch.load(
                WEIGHTS / "dinov2_vits14_pretrain.pth", map_location="cpu", weights_only=True
            )
            model.backbone.load_state_dict(state)
    elif method in MICRONET_METHODS:
        model = MicroNet(k, method == "micronet_unetpp", pretrained)
    elif method == "segformer":
        model = SegFormer(k, pretrained)
    elif method == "camt":
        from camt_adapter import build_student

        return build_student(ROOT / "vendor/camt", k, device=device)
    else:
        raise ValueError(f"Unknown method: {method}")
    return model.to(device)


def load_checkpoint(path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    config = state["config"]
    model = build(config["method"], len(config["classes"]), device, pretrained=False)
    model.load_state_dict(state["model"])
    return model.eval(), config


def optimizer_for(model, method):
    if method in DPT_METHODS:
        groups = [
            {"params": model.backbone.parameters(), "lr": 5e-6},
            {"params": model.head.parameters(), "lr": 2e-4},
        ]
        return torch.optim.AdamW(groups, weight_decay=0.01)
    if method == "segformer":
        groups = [
            {
                "params": [p],
                "lr": 6e-4 if "decode_head" in name else 6e-5,
                "weight_decay": 0.0 if "norm" in name else 0.01,
            }
            for name, p in model.named_parameters()
        ]
        return torch.optim.AdamW(groups)
    return torch.optim.Adam(model.parameters(), lr=1e-3 if method == "camt" else 2e-4)


@torch.no_grad()
def update_ema(student, teacher, iteration):
    momentum = min(1 - 1 / (iteration + 1), 0.996)
    for p, q in zip(student.parameters(), teacher.parameters()):
        q.mul_(momentum).add_(p, alpha=1 - momentum)
    for p, q in zip(student.buffers(), teacher.buffers()):
        q.copy_(p)
