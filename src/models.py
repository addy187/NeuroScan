import torch
import torch.nn as nn
import timm


class BaselineCNN(nn.Module):
    """Model 1: Reproducible 4-block Baseline CNN (benchmark vs. prior year's 71.46% CNN)."""
    def __init__(self, num_classes: int = 4, dropout: float = 0.4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class GatedCrossFusionHead(nn.Module):
    """
    Gated Attention Fusion module combining local ConvNeXt features and global Swin Transformer
    features with learned channel-wise gating + MC Dropout support for uncertainty quantification.
    """
    def __init__(self, dim_local: int, dim_global: int, proj_dim: int = 512, num_classes: int = 4,
                 fusion: str = "gated", dropout: float = 0.35):
        super().__init__()
        self.fusion = fusion
        self.proj_local = nn.Sequential(nn.Linear(dim_local, proj_dim), nn.LayerNorm(proj_dim), nn.GELU())
        self.proj_global = nn.Sequential(nn.Linear(dim_global, proj_dim), nn.LayerNorm(proj_dim), nn.GELU())

        if fusion == "gated":
            self.gate = nn.Sequential(nn.Linear(proj_dim * 2, proj_dim), nn.Sigmoid())
            head_in = proj_dim
        elif fusion == "weighted":
            self.alpha = nn.Parameter(torch.tensor(0.5))
            head_in = proj_dim
        elif fusion == "concat":
            head_in = proj_dim * 2
        else:
            raise ValueError(f"Unsupported fusion mode: {fusion}")

        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(head_in, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, f_local: torch.Tensor, f_global: torch.Tensor) -> torch.Tensor:
        z_l = self.proj_local(f_local)
        z_g = self.proj_global(f_global)

        if self.fusion == "gated":
            g = self.gate(torch.cat([z_l, z_g], dim=-1))
            fused = g * z_l + (1.0 - g) * z_g
        elif self.fusion == "weighted":
            w = torch.sigmoid(self.alpha)
            fused = w * z_l + (1.0 - w) * z_g
        else:
            fused = torch.cat([z_l, z_g], dim=-1)
        return self.head(fused)


class HConvNeXtSwin(nn.Module):
    """
    Model 6 (Proposed 2026 Architecture): Dual-Branch Hybrid ConvNeXt-Tiny + Swin-Tiny
    with Gated Cross-Attention Fusion.
    """
    def __init__(self, num_classes: int = 4, pretrained: bool = True, fusion: str = "gated", dropout: float = 0.35):
        super().__init__()
        self.local_branch = timm.create_model(
            "convnext_tiny.fb_in22k_ft_in1k", pretrained=pretrained, num_classes=0
        )
        self.global_branch = timm.create_model(
            "swin_tiny_patch4_window7_224.ms_in22k_ft_in1k", pretrained=pretrained, num_classes=0
        )
        self.fusion_head = GatedCrossFusionHead(
            dim_local=self.local_branch.num_features,
            dim_global=self.global_branch.num_features,
            proj_dim=512,
            num_classes=num_classes,
            fusion=fusion,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f_local = self.local_branch(x)
        f_global = self.global_branch(x)
        return self.fusion_head(f_local, f_global)


def build_model(model_name: str, num_classes: int = 4, pretrained: bool = True, fusion: str = "gated") -> nn.Module:
    """Factory returning any of the 6 benchmark models."""
    registry = {
        "resnet50": "resnet50.a1_in1k",
        "convnext_tiny": "convnext_tiny.fb_in22k_ft_in1k",
        "vit_base": "vit_base_patch16_224.augreg_in21k_ft_in1k",
        "swin_tiny": "swin_tiny_patch4_window7_224.ms_in22k_ft_in1k",
    }
    if model_name == "baseline_cnn":
        return BaselineCNN(num_classes=num_classes)
    if model_name == "h_convnext_swin":
        return HConvNeXtSwin(num_classes=num_classes, pretrained=pretrained, fusion=fusion)
    if model_name in registry:
        return timm.create_model(registry[model_name], pretrained=pretrained, num_classes=num_classes, drop_rate=0.3)
    raise ValueError(f"Unknown model_name: {model_name}")


def count_parameters_millions(model: nn.Module) -> float:
    return sum(p.numel() for p in model.parameters()) / 1e6
