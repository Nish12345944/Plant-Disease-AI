"""
Corn Plant Phenotyping - Component 3A: Tassel Segmentation Model
Architecture: Lightweight U-Net with Skip Connections
Optimized for rapid training and inference on edge and resource-constrained environments.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Two sequential (Conv3x3 -> BatchNorm -> ReLU) layers."""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class DownBlock(nn.Module):
    """Max-pooling followed by DoubleConv."""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))


class UpBlock(nn.Module):
    """Bilinear upsampling followed by channel concatenation and DoubleConv."""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x_up = self.up(x)
        # Handle spatial dimension padding if odd dimensions arise
        diff_y = skip.size()[2] - x_up.size()[2]
        diff_x = skip.size()[3] - x_up.size()[3]
        if diff_y != 0 or diff_x != 0:
            x_up = F.pad(x_up, [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2])
        x_cat = torch.cat([skip, x_up], dim=1)
        return self.conv(x_cat)


class LightweightTasselUNet(nn.Module):
    """
    Lightweight U-Net for binary semantic tassel segmentation.
    Channel schedule: 3 -> 16 -> 32 -> 64 -> 128 (bottleneck) -> 64 -> 32 -> 16 -> 1.
    Total parameters: ~287,000 (~1.1 MB).
    """
    def __init__(self, in_channels: int = 3, out_channels: int = 1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        # Encoder
        self.inc = DoubleConv(in_channels, 16)
        self.down1 = DownBlock(16, 32)
        self.down2 = DownBlock(32, 64)
        self.bottleneck = DownBlock(64, 128)

        # Decoder with skip connections
        self.up1 = UpBlock(128 + 64, 64)
        self.up2 = UpBlock(64 + 32, 32)
        self.up3 = UpBlock(32 + 16, 16)
        self.outc = nn.Conv2d(16, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder passes
        x1 = self.inc(x)         # 16 channels, H x W
        x2 = self.down1(x1)      # 32 channels, H/2 x W/2
        x3 = self.down2(x2)      # 64 channels, H/4 x W/4
        x4 = self.bottleneck(x3) # 128 channels, H/8 x W/8

        # Decoder passes with skip connections
        d1 = self.up1(x4, x3)    # 64 channels, H/4 x W/4
        d2 = self.up2(d1, x2)    # 32 channels, H/2 x W/2
        d3 = self.up3(d2, x1)    # 16 channels, H x W
        logits = self.outc(d3)   # 1 channel, H x W

        return logits


if __name__ == "__main__":
    net = LightweightTasselUNet()
    x = torch.randn(2, 3, 256, 256)
    out = net(x)
    print("LightweightTasselUNet instantiated successfully.")
    print(f"Input: {x.shape} -> Output: {out.shape}")
    print(f"Total Parameters: {sum(p.numel() for p in net.parameters()):,}")
