"""
KB param sampler - samples realistic Kannala-Brandt distortion parameters
for a 640x640 fisheye output image.

Label vector: [k1, k2, k3, k4, fx, fy, cx, cy]
"""

import numpy as np
from dataclasses import dataclass, asdict


# Plausible ranges calibrated to real fisheye cameras (automotive surround-view)
# kb model: r(theta) = theta + k1*theta^3 + k2*theta^5 + k3*theta^7 + k4*theta^9
# fx/fy on a 640x640 image: ~150-350 covers roughly 120-180 deg FOV
KB_RANGES = {
    "k1": (-0.25,  0.25),
    "k2": (-0.08,  0.08),
    "k3": (-0.04,  0.03),  # negative ok when k4>=0; real WoodScape cameras sit at -0.036...-0.006
    "k4": ( 0.00,  0.01),
    "fx": (150.0,  350.0),
    "fy": (150.0,  350.0),
    # cx/cy expressed as fraction of out_size, centered at 0.5 ± 5%
    "cx_jitter": (-0.05, 0.05),
    "cy_jitter": (-0.05, 0.05),
}


@dataclass
class KBParams:
    k1: float
    k2: float
    k3: float
    k4: float
    fx: float
    fy: float
    cx: float
    cy: float

    def to_list(self):
        return [self.k1, self.k2, self.k3, self.k4, self.fx, self.fy, self.cx, self.cy]

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def columns():
        return ["k1", "k2", "k3", "k4", "fx", "fy", "cx", "cy"]


def sample_kb_params(out_size: int = 640, rng: np.random.Generator = None) -> KBParams:
    if rng is None:
        rng = np.random.default_rng()

    center = out_size / 2.0
    return KBParams(
        k1=float(rng.uniform(*KB_RANGES["k1"])),
        k2=float(rng.uniform(*KB_RANGES["k2"])),
        k3=float(rng.uniform(*KB_RANGES["k3"])),
        k4=float(rng.uniform(*KB_RANGES["k4"])),
        fx=float(rng.uniform(*KB_RANGES["fx"])),
        fy=float(rng.uniform(*KB_RANGES["fy"])),
        cx=float(center + rng.uniform(*KB_RANGES["cx_jitter"]) * out_size),
        cy=float(center + rng.uniform(*KB_RANGES["cy_jitter"]) * out_size),
    )


def sample_batch(n: int, out_size: int = 640, seed: int = None) -> list[KBParams]:
    rng = np.random.default_rng(seed)
    return [sample_kb_params(out_size, rng) for _ in range(n)]
