import torch
import torch.nn as nn

class MDFEBlock(nn.Module):
    """
    Multi-branch Dilated Feature Extraction Block (MDFE-Block) - Lightweight
    """
    def __init__(self, channels, expansion=0.5):
        super(MDFEBlock, self).__init__()
        
        mid_channels = int(channels * expansion)
        
        # --- Part 1 ---
        self.p1_reduce = nn.Sequential(
            nn.Conv2d(channels, mid_channels, 1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.Mish(inplace=True)
        )
        
        self.p1_conv_a = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, 3, padding=2, dilation=2, groups=mid_channels, bias=False),
            nn.Conv2d(mid_channels, mid_channels, 1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.Mish(inplace=True)
        )
        
        self.p1_conv_b = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, 3, padding=4, dilation=4, groups=mid_channels, bias=False),
            nn.Conv2d(mid_channels, mid_channels, 1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.Mish(inplace=True)
        )
        
        self.p1_fusion = nn.Sequential(
            nn.Conv2d(mid_channels * 2, channels, 1, bias=False),
            nn.BatchNorm2d(channels)
        )

        # --- Part 2 ---
        self.p2_reduce = nn.Sequential(
            nn.Conv2d(channels, mid_channels, 1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.SELU(inplace=True)
        )
        
        self.p2_conv_a = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, 3, padding=2, dilation=2, groups=mid_channels, bias=False),
            nn.Conv2d(mid_channels, mid_channels, 1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.SELU(inplace=True)
        )
        
        self.p2_conv_b = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, 3, padding=4, dilation=4, groups=mid_channels, bias=False),
            nn.Conv2d(mid_channels, mid_channels, 1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.SELU(inplace=True)
        )
        
        self.p2_fusion = nn.Sequential(
            nn.Conv2d(mid_channels * 2, channels, 1, bias=False),
            nn.BatchNorm2d(channels)
        )

    def forward(self, x):
        # Part 1
        res1 = x
        x_reduced = self.p1_reduce(x)
        feat_a = self.p1_conv_a(x_reduced) + x_reduced
        feat_b = self.p1_conv_b(x_reduced) + x_reduced
        x1 = self.p1_fusion(torch.cat([feat_a, feat_b], dim=1)) + res1
        
        # Part 2
        res2 = x1
        x1_reduced = self.p2_reduce(x1)
        feat2_a = self.p2_conv_a(x1_reduced)
        feat2_b = self.p2_conv_b(x1_reduced)
        out = self.p2_fusion(torch.cat([feat2_a, feat2_b], dim=1))
        
        return out + res2