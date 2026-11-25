from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

SUPPORTED_BACKBONES = ("resnet18", "mobilenet_v3_small", "efficientnet_b0")


class FruitVegCBIRModel(nn.Module):
    """
    Red neuronal convolucional (CNN) con Transfer Learning y doble función:
      1. Clasificador de frutas y verduras (logits -> probabilidades softmax).
      2. Extractor de embeddings normalizados L2 para recuperación CBIR y detección OOD.
    """

    def __init__(
        self,
        num_classes: int,
        backbone_name: str = "resnet18",
        pretrained: bool = True,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if backbone_name not in SUPPORTED_BACKBONES:
            raise ValueError(
                f"Backbone '{backbone_name}' no soportado. Usa uno de: {SUPPORTED_BACKBONES}"
            )

        self.backbone_name = backbone_name
        self.num_classes = num_classes
        self.dropout_rate = dropout

        if backbone_name == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            net = models.resnet18(weights=weights)
            feat_dim = net.fc.in_features
            net.fc = nn.Identity()
            self.backbone = net
        elif backbone_name == "mobilenet_v3_small":
            weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            net = models.mobilenet_v3_small(weights=weights)
            feat_dim = net.classifier[0].in_features
            net.classifier = nn.Identity()
            self.backbone = net
        elif backbone_name == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            net = models.efficientnet_b0(weights=weights)
            feat_dim = net.classifier[1].in_features
            net.classifier = nn.Identity()
            self.backbone = net
        else:
            raise ValueError(f"Backbone no soportado: {backbone_name}")

        self.feature_dim = feat_dim
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(feat_dim, num_classes)

    def freeze_backbone(self) -> None:
        """Congela los pesos del backbone preentrenado para entrenar solo la cabeza clasificadora."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        for param in self.classifier.parameters():
            param.requires_grad = True

    def unfreeze_backbone(self, partial: bool = True) -> None:
        """
        Descongela el backbone para fine-tuning.
        Si partial=True, descongela únicamente las capas más profundas para mayor estabilidad y rapidez.
        """
        if not partial:
            for param in self.backbone.parameters():
                param.requires_grad = True
            return

        for param in self.backbone.parameters():
            param.requires_grad = False

        if self.backbone_name == "resnet18":
            for layer in (self.backbone.layer3, self.backbone.layer4):
                for param in layer.parameters():
                    param.requires_grad = True
        elif self.backbone_name in ("mobilenet_v3_small", "efficientnet_b0"):
            blocks = list(self.backbone.features.children())
            for block in blocks[-3:]:
                for param in block.parameters():
                    param.requires_grad = True

        for param in self.classifier.parameters():
            param.requires_grad = True

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(x)
        if features.ndim > 2:
            features = torch.flatten(features, 1)
        embeddings = F.normalize(features, p=2, dim=1)
        logits = self.classifier(self.dropout(features))
        return logits, embeddings


def save_checkpoint(
    model: FruitVegCBIRModel,
    class_names: list[str],
    output_path: str | Path,
    image_size: int = 224,
    history: dict[str, list[float]] | None = None,
    metrics: dict[str, Any] | None = None,
    ood_thresholds: dict[str, float] | None = None,
) -> Path:
    """Guarda el checkpoint completo del modelo junto con sus metadatos."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "backbone_name": model.backbone_name,
        "num_classes": model.num_classes,
        "dropout": model.dropout_rate,
        "feature_dim": model.feature_dim,
        "image_size": image_size,
        "class_names": list(class_names),
        "state_dict": model.state_dict(),
        "history": history or {},
        "metrics": metrics or {},
        "ood_thresholds": ood_thresholds or {},
    }
    torch.save(payload, output_path)
    return output_path


def load_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device | str = "cpu",
) -> tuple[FruitVegCBIRModel, dict[str, Any]]:
    """Carga un checkpoint entrenado y retorna (model, metadata)."""
    device = torch.device(device)
    payload = torch.load(Path(checkpoint_path), map_location=device, weights_only=False)
    model = FruitVegCBIRModel(
        num_classes=int(payload["num_classes"]),
        backbone_name=str(payload["backbone_name"]),
        pretrained=False,
        dropout=float(payload.get("dropout", 0.2)),
    )
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    metadata = {k: v for k, v in payload.items() if k != "state_dict"}
    return model, metadata
