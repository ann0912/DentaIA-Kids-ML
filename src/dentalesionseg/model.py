"""U-Net with ResNet-34 encoder for lesion segmentation.

BLOCKED: requires a dataset of verified lesion masks before training.
Architecture is structurally complete and passes synthetic forward passes.
"""
import torch
import torch.nn as nn
import torchvision.models as models


class _ConvBnRelu(nn.Sequential):
    def __init__(self, in_ch, out_ch):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class _DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.conv = nn.Sequential(
            _ConvBnRelu(in_ch // 2 + skip_ch, out_ch),
            _ConvBnRelu(out_ch, out_ch),
        )

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape != skip.shape:
            dh = skip.shape[2] - x.shape[2]
            dw = skip.shape[3] - x.shape[3]
            x = nn.functional.pad(x, [0, dw, 0, dh])
        return self.conv(torch.cat([x, skip], dim=1))


class UNetResNet34(nn.Module):
    """U-Net with ResNet-34 encoder.

    Input:  (B, 3, H, W) — expects H and W divisible by 32.
    Output: (B, num_classes, H, W) — raw logits (no sigmoid).
    """

    def __init__(self, num_classes: int = 1, pretrained_encoder: bool = False):
        super().__init__()
        weights = models.ResNet34_Weights.DEFAULT if pretrained_encoder else None
        enc = models.resnet34(weights=weights)
        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)
        self.pool = enc.maxpool
        self.enc1 = enc.layer1
        self.enc2 = enc.layer2
        self.enc3 = enc.layer3
        self.enc4 = enc.layer4
        self.bottleneck = nn.Sequential(
            _ConvBnRelu(512, 512),
            _ConvBnRelu(512, 512),
        )
        self.dec4 = _DecoderBlock(512, 256, 256)
        self.dec3 = _DecoderBlock(256, 128, 128)
        self.dec2 = _DecoderBlock(128,  64,  64)
        self.dec1 = _DecoderBlock( 64,  64,  32)
        self.up_final = nn.ConvTranspose2d(32, 32, kernel_size=2, stride=2)
        self.head = nn.Conv2d(32, num_classes, kernel_size=1)

    def forward(self, x):
        s0 = self.stem(x)
        s1 = self.enc1(self.pool(s0))
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        s4 = self.enc4(s3)
        x = self.bottleneck(s4)
        x = self.dec4(x, s3)
        x = self.dec3(x, s2)
        x = self.dec2(x, s1)
        x = self.dec1(x, s0)
        x = self.up_final(x)
        return self.head(x)


def build_model(num_classes: int = 1, pretrained_encoder: bool = False) -> UNetResNet34:
    return UNetResNet34(num_classes=num_classes, pretrained_encoder=pretrained_encoder)
