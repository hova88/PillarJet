"""PillarJet. NHWC residual stages and a five-branch CenterPoint head."""

import torch
from torch import nn

NAMES = ("heatmap", "reg", "height", "dim", "rot")
SIDE = 288


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.depth = nn.Conv2d(c, c, 7, padding=3, groups=c)
        self.mix = nn.Sequential(
            nn.LayerNorm(c, eps=1e-6),
            nn.Linear(c, 4 * c),
            nn.GELU(approximate="tanh"),
            nn.Linear(c * 4, c),
        )

    def forward(self, x):
        return x + self.mix(self.depth(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1))


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.ModuleList(
            [nn.Sequential(nn.Conv2d(192, 128, 1), nn.ReLU())]
            + [
                nn.Sequential(
                    nn.ConvTranspose2d(192, 128, s, s, bias=False),
                    nn.BatchNorm2d(128, eps=0.001),
                    nn.ReLU(),
                )
                for s in [2, 4]
            ]
        )
        self.shared = nn.Sequential(nn.Conv2d(384, 64, 3, padding=1), nn.ReLU())
        self.heads = nn.ModuleList(
            nn.Sequential(nn.Conv2d(64, 64, 1), nn.ReLU(), nn.Conv2d(64, c, 1))
            for c in [5, 2, 1, 3, 2]
        )
        nn.init.constant_(self.heads[0][-1].bias, -2.19)

    def forward(self, *features):
        x = torch.cat(
            [
                layer(f.permute(0, 3, 1, 2).float())
                for f, layer in zip(features, self.up)
            ],
            1,
        )
        x = self.shared(x)
        heat, reg, z, dim, rot = [h(x).float() for h in self.heads]
        # Preserve the wire order used by the CUDA decoder.
        return heat, reg, z, dim[:, [1, 0, 2]], -rot[:, [1, 0]]


class PillarJet(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Linear(10, 16)
        self.second = nn.Linear(32, 32)
        self.stages = nn.ModuleList(
            nn.Sequential(*(Block(32 if i == 0 else 192) for _ in range(n)))
            for i, n in enumerate([3, 3, 2, 1, 1])
        )
        self.down = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(c), nn.Linear(4 * c, 192))
            for c in (32, 192, 192, 192)
        )
        self.norm = nn.ModuleList(nn.LayerNorm(192, eps=1e-6) for _ in range(3))
        self.head = Head()

    def encode(self, features, index, cells, batch):
        # One zero representative per partially occupied cell matches 32 padded lanes.
        def pool(x):
            return x.new_zeros((len(cells), x.size(1))).scatter_reduce_(
                0, index[:, None].expand_as(x), x, "amax", include_self=False
            )

        h = self.first(features).relu()
        v = pool(self.second(torch.cat((h, pool(h)[index]), 1)).relu())
        return (
            v.new_zeros((batch * SIDE * SIDE, 32))
            .index_copy_(0, cells, v)
            .view(batch, SIDE, SIDE, 32)
        )

    def forward(self, features, index, cells, batch):
        return self.dense(self.encode(features, index, cells, batch))

    def dense(self, x):
        out = []
        for i, stage in enumerate(self.stages):
            if i:
                norm, reduce = self.down[i - 1]
                n, d, _, c = x.shape
                x = (
                    norm(x)
                    .reshape(n, d // 2, 2, d // 2, 2, c)
                    .transpose(2, 3)
                    .reshape(n, d // 2, d // 2, c * 4)
                )
                x = reduce(x)
            x = stage(x)
            if i >= 2:
                out.append(self.norm[i - 2](x))
        return self.head(*out)
