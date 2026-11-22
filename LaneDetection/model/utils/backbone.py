import warnings
from pathlib import Path
from typing import Optional
from ultralytics import YOLO

import torch
import torch.nn as nn


class YOLO26Backbone(nn.Module):
    """Run YOLO26 layers through `tap_index` and return that feature map.

    `weights` takes priority over the standard Ultralytics checkpoint. When
    provided, the path must exist and loading errors are raised to the caller.
    `frozen_stages` freezes layers 0 through that index; -1 freezes none.
    Frozen batch normalization layers remain in evaluation mode when training.
    """

    def __init__(self,
                 scale: str = 'n',
                 tap_index: int = 19,
                 pretrained: bool = True,
                 weights: Optional[str] = None,
                 task: str = 'detect',
                 frozen_stages: int = -1,
                 freeze_bn: bool = False,
                 expected_stride: Optional[int] = 16):
        super().__init__()
        from ultralytics import YOLO

        suffix = {'detect': '', 'segment': '-seg'}[task]
        stem = f'yolo26{scale}{suffix}'
        if weights is not None:
            src = weights
        elif pretrained:
            src = f'{stem}.pt'
        else:
            src = f'{stem}.yaml'

        if weights is not None and not Path(weights).is_file():
            raise FileNotFoundError(f"Backbone checkpoint does not exist: {weights}")
        full = YOLO(src).model  # Load the requested checkpoint or model definition directly.

        n_total = len(full.model)
        assert 0 <= tap_index < n_total - 1, f'tap_index phải trong [0, {n_total - 2}]'

        # Keep only layers 0 through tap_index; discard the later detection head.
        self.layers = nn.ModuleList(list(full.model)[:tap_index + 1])
        self.from_idx = [module.f for module in self.layers]
        self.tap_index = tap_index
        del full

        # Layer nào có output bị một Concat phía sau đọc lại thì phải cache.
        save = set()
        for f in self.from_idx:
            for j in ([f] if isinstance(f, int) else f):
                if j != -1:
                    save.add(j)
        self.save = frozenset(save)

        if frozen_stages < -1 or frozen_stages >= len(self.layers):
            raise ValueError(f"frozen_stages must be between -1 and {len(self.layers) - 1}")
        self.frozen_stages = frozen_stages
        self.freeze_bn = freeze_bn
        self._freeze()

        self.out_channels, self.output_stride = self._probe()
        if expected_stride is not None and self.output_stride != expected_stride:
            warnings.warn(
                f"tap_index={tap_index} produced stride {self.output_stride}; "
                f"expected {expected_stride}"
            )

    # ---------------- helpers
    def _freeze(self):
        for i, m in enumerate(self.layers):
            if i <= self.frozen_stages:
                for p in m.parameters():
                    p.requires_grad_(False)
            else:
                for p in m.parameters():
                    p.requires_grad_(True)

    @torch.no_grad()
    def _probe(self, size: int = 64):
        """Measure output channels and stride with a small dummy input."""
        was_training = self.training
        self.eval()
        y = self.forward(torch.zeros(1, 3, size, size))
        self.train(was_training)
        return y.shape[1], size // y.shape[-1]

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self.freeze_bn:
            for i, m in enumerate(self.layers):
                if i <= self.frozen_stages:
                    m.eval()
        return self

    # -------------- forward
    def forward(self, x):
        cache = {}
        for i, (m, f) in enumerate(zip(self.layers, self.from_idx)):
            if isinstance(f, int):
                x = m(x if f == -1 else cache[f])
            else:
                x = m([x if j == -1 else cache[j] for j in f])
            if i in self.save:
                cache[i] = x
        return x


if "__main__" == __name__:
    tap = 19
    bb = YOLO26Backbone(scale='n', tap_index=tap, pretrained=True)
    y = bb(torch.randn(2, 3, 288, 800))
    print(f'tap {tap:>2} | cache={sorted(bb.save)} | out {tuple(y.shape)} | '
        f'C={bb.out_channels} stride={bb.output_stride} | '
        f'{sum(p.numel() for p in bb.parameters()) / 1e6:.2f} M')
