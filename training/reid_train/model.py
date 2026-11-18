"""OSNet-AIN backbone (the project's own definition) + training heads."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn

# The model code lives in src/ of the project; the Kaggle bundle ships it too.
PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
from src.osnet_ain import OSNetAIN, osnet_ain_x1_0  # noqa: E402

BACKBONE = ("conv1", "conv2", "pool2", "conv3", "pool3", "conv4")


def load_weights(model: nn.Module, path: Path) -> tuple[int, int]:
    """Load every tensor whose name and shape match (same rules as src/reid.py)."""
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    for key in ("state_dict", "model_state_dict", "model"):
        if isinstance(checkpoint, dict) and isinstance(checkpoint.get(key), dict):
            checkpoint = checkpoint[key]
    current = model.state_dict()
    compatible = {}
    for raw, value in checkpoint.items():
        key = str(raw)
        for prefix in ("module.", "model."):
            if key.startswith(prefix):
                key = key[len(prefix):]
        if key in current and current[key].shape == value.shape:
            compatible[key] = value
    model.load_state_dict(compatible, strict=False)
    return len(compatible), len(current)


class ReIDNet(nn.Module):
    """Backbone producing the 512-d embedding the pipeline uses, + one ID head per dataset."""

    def __init__(self, classes_per_dataset: list[int], weights: Path | None = None) -> None:
        super().__init__()
        self.backbone: OSNetAIN = osnet_ain_x1_0(num_classes=1)
        if weights is not None:
            loaded, total = load_weights(self.backbone, weights)
            print(f"loaded {loaded}/{total} tensors from {weights}")
        self.heads = nn.ModuleList(nn.Linear(512, n) for n in classes_per_dataset)
        for head in self.heads:
            nn.init.normal_(head.weight, std=0.001)
            nn.init.zeros_(head.bias)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """The exact feature ReIDModel computes at inference (before L2 normalisation)."""
        b = self.backbone
        f = b.global_avgpool(b.featuremaps(x)).flatten(1)
        return b.fc(f)

    def forward(self, x: torch.Tensor, dataset: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.embed(x)
        return features, self.heads[dataset](features)

    def freeze_backbone(self, frozen: bool) -> None:
        """Train only the embedding layer and heads while the new heads are random."""
        for name in BACKBONE:
            module = getattr(self.backbone, name)
            for p in module.parameters():
                p.requires_grad = not frozen
            module.train(not frozen and self.training)

    def export_state(self) -> dict:
        """State dict loadable by src/reid.py (classifier left at its 1-class shape)."""
        return {k: v.detach().cpu() for k, v in self.backbone.state_dict().items()}
