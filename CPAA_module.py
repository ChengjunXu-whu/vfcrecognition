import torch
import torch.nn as nn

class SCABranch(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv_local = nn.Conv2d(dim, dim, 5, padding=2, groups=dim)
        self.conv_global = nn.Conv2d(dim, dim, 5, padding=6, dilation=3, groups=dim)
        self.conv_spatial = nn.Conv2d(dim, dim, 7, padding=3, groups=dim)
        self.conv_1x1 = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        feat_sum = self.conv_local(x) + self.conv_global(x)
        attn_map = self.conv_1x1(self.conv_spatial(feat_sum))
        return x * torch.sigmoid(attn_map)

class PLABranch(nn.Module):
    def __init__(self, inp, oup, reduction=16):
        super(PLABranch, self).__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        mip = max(8, inp // reduction)
        
        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = nn.Mish(inplace=True) 
        self.conv_h = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        identity = x
        n, c, h, w = x.size()
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)
        y = torch.cat([x_h, x_w], dim=2)
        y = self.act(self.bn1(self.conv1(y)))
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)
        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()
        return identity * a_h * a_w

class DSCAModule(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.sca_stream = SCABranch(dim)
        self.pla_stream = PLABranch(dim, dim)
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(dim, dim, 1),
            nn.BatchNorm2d(dim)
        )

    def forward(self, x):
        feat_sca = self.sca_stream(x)
        feat_pla = self.pla_stream(x)
        out = self.fusion_conv(feat_sca + feat_pla)
        return out + x