import torch
import torch.nn as nn

try:
    from mdfe_block import MDFEBlock
    from dsca_module import DSCAModule
except ImportError as e:
    print(f"[Error] {e}. Please ensure mdfe_block.py and dsca_module.py exist.")
    exit(1)

class MS_DARBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.extract = MDFEBlock(channels=dim)
        self.enhance = DSCAModule(dim=dim)
    def forward(self, x):
        return self.enhance(self.extract(x))

class MSDARNet(nn.Module):
    # Lightweight config
    def __init__(self, num_classes=21, in_chans=3, depths=[1, 1, 1, 1], dims=[64, 128, 256, 512]):
        super().__init__()
        self.num_classes = num_classes
        
        # Stem (4x Downsampling)
        self.stem = nn.Sequential(
            nn.Conv2d(in_chans, dims[0]//2, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(dims[0]//2),
            nn.Mish(inplace=True),
            nn.Conv2d(dims[0]//2, dims[0], 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(dims[0]),
            nn.Mish(inplace=True)
        )
        
        self.stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        curr_dim = dims[0]
        
        for i in range(4):
            blocks = [MS_DARBlock(curr_dim) for _ in range(depths[i])]
            self.stages.append(nn.Sequential(*blocks))
            
            if i < 3:
                next_dim = dims[i+1]
                self.downsamples.append(nn.Sequential(
                    nn.Conv2d(curr_dim, curr_dim, 3, stride=2, padding=1, groups=curr_dim, bias=False),
                    nn.Conv2d(curr_dim, next_dim, 1, bias=False),
                    nn.BatchNorm2d(next_dim),
                    nn.Mish(inplace=True)
                ))
                curr_dim = next_dim

        self.gap = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(dims[-1], num_classes)
        
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        for i in range(4):
            x = self.stages[i](x)
            if i < 3: x = self.downsamples[i](x)
        x = self.gap(x).flatten(1)
        x = self.head(x)
        return x

if __name__ == "__main__":
    model = MSDARNet()
    print("Lightweight MS-DARNet initialized.")