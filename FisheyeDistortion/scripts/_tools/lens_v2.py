"""
v2 lens sampler - draws a physical fisheye curve first, then fits the KB label to it.

v1 drew k1..k4, fx and fy independently from boxes. That produced curves that fold back before
90 deg (~26% of draws), fx/fy ratios up to ~2.3 and a focal range unrelated to the image circle.

v2 builds the curve the way a lens designer would describe it:
  1. half-FOV at the image-circle rim     theta_max  ~ U(THETA_MAX_DEG)
  2. image-circle radius on the 640 frame  R_rim      ~ U(R_RIM_PX)
  3. projection shape g(theta) = Dirichlet blend of equidistant / equisolid / stereographic /
     WoodScape (all have slope 1 at theta=0, all increase up to 110 deg)
  4. f = R_rim / g(theta_max), fx = fy = f   (square pixels, aspect is never squashed)
  5. k1..k4 by linear least squares:  g(theta) - theta = k1 t^3 + k2 t^5 + k3 t^7 + k4 t^9
cx, cy stay at the frame centre.

The label is the fitted KB curve, and rendering inverts that same curve, so image and label agree
exactly regardless of the fit residual.

Label vector: [k1, k2, k3, k4, fx, fy, cx, cy]  (same as v1)
"""

from dataclasses import dataclass

import numpy as np

from sampler import KBParams


OUT_SIZE = 640
THETA_MAX_DEG = (80.0, 110.0)   # street video estimates span 80..114 deg; WoodScape ~95 deg
R_RIM_PX = (230.0, 320.0)       # street video rim = 247 px; 320 = circle touches the frame edge

# WoodScape shape, normalised to slope 1: the median of the ~11 fitted calibrations (640 scale)
WS_K = (0.004, 0.060, -0.027, 0.0045)

SHAPES = ("equidistant", "equisolid", "stereographic", "woodscape")

# User's original idea, kept for comparison: uniform over the WoodScape min-max box
WS_BOX = {"k1": (-0.016, 0.023), "k2": (0.025, 0.077), "k3": (-0.036, -0.006),
          "k4": (0.001, 0.006), "fx": (166.6, 169.4)}


# ── projection shapes (r / f as a function of theta) ─────────────────────────

def _kb_poly(theta, k):
    t2 = theta * theta
    return theta * (1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3]))))


def shape_curve(name: str, theta: np.ndarray) -> np.ndarray:
    if name == "equidistant":
        return theta.copy()
    if name == "equisolid":
        return 2.0 * np.sin(theta / 2.0)
    if name == "stereographic":
        return 2.0 * np.tan(theta / 2.0)
    if name == "woodscape":
        return _kb_poly(theta, WS_K)
    raise ValueError(name)


# ── sampling ─────────────────────────────────────────────────────────────────

@dataclass
class LensSample:
    params: KBParams
    theta_max: float          # rad, angle at the rim
    r_rim: float              # px, image-circle radius
    weights: tuple            # shape blend, same order as SHAPES
    fit_err_px: float         # max |KB fit - target curve| inside the circle
    flat_half_fov: float | None = None   # rad, v3 flat source only: half-view of the square crop


def fit_kb(theta: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Least-squares k1..k4 so that theta*(1 + k1 t^2 + ...) matches g (slope at 0 fixed to 1)."""
    A = np.stack([theta**3, theta**5, theta**7, theta**9], 1)
    k, *_ = np.linalg.lstsq(A, g - theta, rcond=None)
    return k


def is_monotonic(k, f: float, theta_max: float) -> bool:
    t = np.linspace(0.0, theta_max, 800)
    return bool(np.all(np.diff(f * _kb_poly(t, k)) > 0))


def sample_lens(rng: np.random.Generator, out_size: int = OUT_SIZE,
                max_tries: int = 50) -> LensSample:
    c = out_size / 2.0
    for _ in range(max_tries):
        theta_max = np.radians(rng.uniform(*THETA_MAX_DEG))
        r_rim = rng.uniform(*R_RIM_PX)
        w = rng.dirichlet(np.full(len(SHAPES), 0.7))

        theta = np.linspace(0.0, theta_max, 400)
        g = sum(wi * shape_curve(s, theta) for wi, s in zip(w, SHAPES))
        f = r_rim / g[-1]
        k = fit_kb(theta, g)
        if not is_monotonic(k, f, theta_max):
            continue
        err = float(np.max(np.abs(f * (_kb_poly(theta, k) - g))))
        p = KBParams(k1=float(k[0]), k2=float(k[1]), k3=float(k[2]), k4=float(k[3]),
                     fx=float(f), fy=float(f), cx=c, cy=c)
        return LensSample(p, float(theta_max), float(r_rim), tuple(float(x) for x in w), err)
    raise RuntimeError("no monotonic lens found")


def sample_ws_box(rng: np.random.Generator, out_size: int = OUT_SIZE) -> KBParams:
    """The min-max WoodScape box (no rejection) - only used to plot what it would cover."""
    c = out_size / 2.0
    d = {n: float(rng.uniform(*WS_BOX[n])) for n in WS_BOX}
    return KBParams(k1=d["k1"], k2=d["k2"], k3=d["k3"], k4=d["k4"],
                    fx=d["fx"], fy=d["fx"], cx=c, cy=c)


# ── v3: eyeballed k box + fx derived from where the content should end ───────

# Ranges set by eye in kb_tuner.html (2026-10-30). Draws whose curve folds are redrawn.
KB_BOX_V3 = {"k1": (-0.02, 0.014), "k2": (-0.08, 0.0115), "k3": (0.0, 0.02), "k4": (-0.0018, 0.001)}
FLAT_HFOV_DEG = (135.0, 150.0)  # view assumed for the square flat crop (side to side)
# Panorama squares are exact pinhole views, so they can be cut much wider: rims ~72-88 deg, covering
# the street camera (85.8 deg). Flat photos stay narrow: past ~150 deg their centre is upsampled 4-8x.
PANO_SQUARE_HFOV_DEG = (172.0, 179.0)   # rims 80-89 deg with PANO_MIN_RIM_DEG: bow ~38-46% (street 42.7%)
PANO_MIN_RIM_DEG = 80.0                 # below this a panorama square bends too little (user, preview #44)
FLAT_RHO = (1.0, 1.08)          # crop edge at this multiple of the rim radius (>= 1: circle full)
PANO_THETA_RIM_DEG = (85.0, 100.0)
FX_CLAMP = (110.0, 320.0)       # fx outside this is redrawn, not clipped: clipping shrinks / grows the disc
# Tagged sweeps (kb_tuner_records.csv, 2026-10-31): cells whose rim is stretched more than this were
# bad (127 of 135 bad, 0 of 6 good beyond it). Slope at the rim / average slope; equidistant = 1,
# equisolid ~0.79 and stereographic ~1.57 at 90 deg; the street lens is ~0.5-0.8.
EDGE_STRETCH_MAX = 1.5


def edge_stretch(k, theta: float) -> float:
    """dr/dtheta at theta divided by r/theta: >1 the rim is stretched, <1 squeezed (equidistant = 1)."""
    t2 = theta * theta
    slope = 1 + t2 * (3 * k[0] + t2 * (5 * k[1] + t2 * (7 * k[2] + t2 * 9 * k[3])))
    return float(slope / (1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3])))))


def sample_k_v3(rng: np.random.Generator, theta_check: float = np.radians(100.0),
                max_tries: int = 200) -> np.ndarray:
    t = np.linspace(0.0, theta_check, 600)
    for _ in range(max_tries):
        k = np.array([rng.uniform(*KB_BOX_V3[n]) for n in ("k1", "k2", "k3", "k4")])
        if np.all(np.diff(_kb_poly(t, k)) > 0):
            return k
    raise RuntimeError("no monotonic k found")


def sample_lens_v3(rng: np.random.Generator, source: str, out_size: int = OUT_SIZE, hfov_deg=FLAT_HFOV_DEG,
                   max_tries: int = 500) -> LensSample:
    """source = "flat": fx puts the square crop's edge at FLAT_RHO x rim (theta_max = edge angle);
       source = "pano": fx puts PANO_THETA_RIM_DEG at the rim.
    Redrawn when fx falls outside FX_CLAMP or the rim is stretched past EDGE_STRETCH_MAX."""
    if source not in ("flat", "pano"):
        raise ValueError(source)
    c = out_size / 2.0
    t = np.linspace(0.0, np.radians(110.0), 4000)
    for _ in range(max_tries):
        k = sample_k_v3(rng)
        r_rim = rng.uniform(*R_RIM_PX)
        if source == "flat":
            theta_edge = np.radians(rng.uniform(*hfov_deg)) / 2.0
            f = rng.uniform(*FLAT_RHO) * r_rim / _kb_poly(theta_edge, k)
        else:
            f = r_rim / _kb_poly(np.radians(rng.uniform(*PANO_THETA_RIM_DEG)), k)
            theta_edge = None
        if not FX_CLAMP[0] <= f <= FX_CLAMP[1]:
            continue
        f = float(f)
        g = _kb_poly(t, k)
        rising = np.nonzero(np.diff(g) <= 0)[0]              # interp needs the rising part only:
        end = rising[0] + 1 if len(rising) else len(t)       # past a fold it returned the table end
        theta_rim = float(np.interp(r_rim / f, g[:end], t[:end]))
        if edge_stretch(k, theta_rim) <= EDGE_STRETCH_MAX:
            break
    else:
        raise RuntimeError("no lens within FX_CLAMP and EDGE_STRETCH_MAX")
    p = KBParams(k1=float(k[0]), k2=float(k[1]), k3=float(k[2]), k4=float(k[3]),
                 fx=f, fy=f, cx=c, cy=c)
    return LensSample(p, theta_rim, float(r_rim), (), 0.0, theta_edge)


class LensBank:
    """Valid lenses drawn so that k1, k2, k3 and k4 are each evenly spread over their KB_BOX_V3 range
    (user, 2026-10-31). Plain sampling leaves the low ends of k2 / k3 at 4-5% per tenth instead of 10%,
    because the fold / fx / edge-stretch rules reject more there. A pool of valid lenses is weighted by
    raking (each k's ten bins scaled to equal weight in turn, repeated) and draws use those weights.
    The rules couple the k's, so their correlations stay (k2-k3 about -0.65)."""

    def __init__(self, rng: np.random.Generator, hfov_deg, pool: int = 100_000, bins: int = 10,
                 rounds: int = 50, accept=None, max_draws: int | None = None):
        """accept(L) -> bool keeps only lenses that pass an extra rule (e.g. a flat photo's zoom limit);
        self.ok is False when some tenth of a k range ends up empty, so it cannot be balanced."""
        self.lenses = []
        for _ in range(max_draws or 4 * pool):
            L = sample_lens_v3(rng, "flat", hfov_deg=hfov_deg)
            if accept is None or accept(L):
                self.lenses.append(L)
                if len(self.lenses) >= pool:
                    break
        self.ok = len(self.lenses) >= pool // 4
        if not self.lenses:
            self.p = np.zeros(0)
            return
        pool = len(self.lenses)
        names = ("k1", "k2", "k3", "k4")
        k = np.array([[getattr(L.params, n) for n in names] for L in self.lenses])
        b = np.stack([np.clip(((k[:, j] - KB_BOX_V3[n][0]) / (KB_BOX_V3[n][1] - KB_BOX_V3[n][0]) * bins)
                              .astype(int), 0, bins - 1) for j, n in enumerate(names)], 1)
        counts = np.stack([np.bincount(b[:, j], minlength=bins) for j in range(4)])
        self.ok = self.ok and bool((counts >= 20).all())
        w = np.ones(pool)
        for _ in range(rounds):
            for j in range(4):
                tot = np.bincount(b[:, j], weights=w, minlength=bins)
                w *= (tot.mean() / np.maximum(tot, 1e-12))[b[:, j]]
        w = np.nan_to_num(w, nan=0.0, posinf=0.0)
        self.p = w / w.sum() if w.sum() > 0 else np.full(pool, 1.0 / pool)

    def draw(self, rng: np.random.Generator) -> LensSample:
        return self.lenses[rng.choice(len(self.lenses), p=self.p)]


# Flat photos bend as far as their resolution allows (user, 2026-10-31): the square is assumed wider
# (stronger bend) only while the fisheye centre is stretched at most FLAT_MAX_ZOOM x the photo pixels.
FLAT_MAX_ZOOM = 2.0
FLAT_SIDE_CLASSES = (720, 900, 1080, 1400, 2000)             # photo short side, lower edge of each class
FLAT_WIDTH_BANDS = ((135.0, 145.0), (145.0, 155.0), (155.0, 163.0), (163.0, 172.0))


def flat_zoom(L: LensSample, side: int) -> float:
    """Centre stretch: fisheye pixels per photo pixel at the centre (photo square of this side)."""
    return L.params.fx / ((side / 2.0) / np.tan(L.flat_half_fov))


class FlatLensChooser:
    """Per photo resolution class, the widest width band whose lenses (all within the zoom limit) can
    still be balanced in k1-k4; 70% of draws use it, 30% the band below, for variety."""

    def __init__(self, rng: np.random.Generator, pool: int = 20_000):
        self.choice = {}
        for side in FLAT_SIDE_CLASSES:
            found = []
            for band in reversed(FLAT_WIDTH_BANDS):
                bank = LensBank(rng, band, pool=pool, accept=lambda L, s=side: flat_zoom(L, s) <= FLAT_MAX_ZOOM)
                if bank.ok:
                    found.append((band, bank))
                    if len(found) == 2:
                        break
            if not found:                                     # tiny photos: the narrowest band, no zoom rule
                found = [(FLAT_WIDTH_BANDS[0], LensBank(rng, FLAT_WIDTH_BANDS[0], pool=pool))]
            self.choice[side] = found
            print(f"  flat lenses for short side >= {side}: widths {[b for b, _ in found]}", flush=True)

    def draw(self, rng: np.random.Generator, side: int) -> LensSample:
        cls = max([c for c in FLAT_SIDE_CLASSES if c <= side] or [FLAT_SIDE_CLASSES[0]])
        found = self.choice[cls]
        bank = found[0][1] if len(found) == 1 or rng.random() < 0.7 else found[1][1]
        return bank.draw(rng)


# ── curve helpers shared by the renderers ────────────────────────────────────

def radius_px(p: KBParams, theta: np.ndarray) -> np.ndarray:
    """Normalised KB radius (multiply by fx / fy for pixels)."""
    return _kb_poly(theta, (p.k1, p.k2, p.k3, p.k4))


UNDIST_CAP_DEG = 88.0   # a pinhole view reaches 90 deg only at infinity
CUBE_FROM_DEG = 75.0    # rims past this streak a single pinhole view: show five 90 deg faces instead


def line_bow(k, f: float, theta_rim_deg: float, rho: float = 0.5) -> float:
    """How strongly straight lines bend, read off the image alone (so the zoom ambiguity does not matter):
    the straight line whose point nearest the centre sits at rho x the rim radius; its sag across the
    circle in % of the rim radius. Set almost entirely by the rim angle: 68 deg ~24%, 80 deg ~35%,
    86 deg ~43% (street camera 42.7%), 95 deg ~50%."""
    t = np.linspace(0.0, np.radians(theta_rim_deg), 3000)
    g = _kb_poly(t, k)
    th0 = np.interp(rho * g[-1], g, t)
    sv = np.linspace(0.0, np.pi / 2, 4000)
    th = np.arccos(np.cos(sv) * np.cos(th0))
    ok = th <= np.radians(theta_rim_deg)
    sv, th = sv[ok], th[ok]
    y = f * _kb_poly(th, k) * np.cos(sv) * np.sin(th0) / np.maximum(np.sin(th), 1e-12)
    return float(100.0 * (y[0] - y[-1]) / (f * g[-1]))


def undistort_full(img: np.ndarray, p: KBParams, theta_rim_deg: float, out: int = 1024,
                   rim_at: float = 0.8, cap_deg: float = UNDIST_CAP_DEG):
    """Pinhole undistortion of the whole distorted frame with the label's own lens, black background.
    No rim mask: every pixel of the distorted image is mapped as it is. The canvas scale puts the
    content rim at rim_at x the half-width, so the picture stays readable and the black margin
    around it shows the frame beyond the rim."""
    import cv2
    k = (p.k1, p.k2, p.k3, p.k4)
    f_new = rim_at * (out / 2.0) / np.tan(np.radians(min(theta_rim_deg, cap_deg)))
    u = (np.arange(out, dtype=np.float64) - out / 2.0 + 0.5) / f_new
    xu, yu = np.meshgrid(u, u)
    rho = np.hypot(xu, yu)
    theta = np.arctan(rho)
    rd = _kb_poly(theta, k)
    s = np.where(rho > 0, rd / np.maximum(rho, 1e-12), 1.0)
    mx = (p.fx * xu * s + p.cx).astype(np.float32)
    my = (p.fy * yu * s + p.cy).astype(np.float32)
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


# face -> camera rotation of each 90 deg pinhole face (camera: x right, y down, z forward)
_CUBE_FACES = {
    "front": np.eye(3),
    "right": np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float),
    "left":  np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], float),
    "down":  np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float),
    "up":    np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float),
}
_CUBE_CELL = {"up": (0, 1), "left": (1, 0), "front": (1, 1), "right": (1, 2), "down": (2, 1)}


def undistort_cube(img: np.ndarray, p: KBParams, face: int = 342) -> np.ndarray:
    """Undistortion for wide rims: five flat 90 deg views (front, left, right, up, down) as an unfolded
    cube, 3*face square, black background. No rim mask and nothing cropped (side faces reach 135 deg).
    Straight lines are straight inside each face and bend only where two faces meet."""
    import cv2
    k = (p.k1, p.k2, p.k3, p.k4)
    t = np.linspace(0.0, np.radians(135.0), 2701)                # past a fold the curve maps back inside
    fall = np.nonzero(np.diff(_kb_poly(t, k)) <= 0)[0]          # the image: those rays have no pixel
    theta_ok = t[fall[0]] if len(fall) else np.inf
    out = np.zeros((3 * face, 3 * face, 3), img.dtype)
    u = (np.arange(face, dtype=np.float64) + 0.5) / face * 2.0 - 1.0
    uu, vv = np.meshgrid(u, u)
    rays = np.stack([uu, vv, np.ones_like(uu)], -1)
    for name, R in _CUBE_FACES.items():
        d = rays @ R.T
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        theta = np.arccos(np.clip(d[..., 2], -1.0, 1.0))
        rho = np.hypot(d[..., 0], d[..., 1])
        s = np.where(rho > 1e-12, _kb_poly(theta, k) / np.maximum(rho, 1e-12), 0.0)
        valid = theta < theta_ok
        mx = np.where(valid, p.fx * d[..., 0] * s + p.cx, -1).astype(np.float32)
        my = np.where(valid, p.fy * d[..., 1] * s + p.cy, -1).astype(np.float32)
        r0, c0 = _CUBE_CELL[name]
        out[r0 * face:(r0 + 1) * face, c0 * face:(c0 + 1) * face] = cv2.remap(
            img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    cv2.rectangle(out, (face, face), (2 * face - 1, 2 * face - 1), (90, 90, 90), 1)   # front face outline
    return out


def undistort_check(img: np.ndarray, p: KBParams, theta_rim_deg: float, out: int = 1024):
    """The check view: one pinhole image up to CUBE_FROM_DEG, the five-face cube beyond."""
    if theta_rim_deg <= CUBE_FROM_DEG:
        return undistort_full(img, p, theta_rim_deg, out=out), "single"
    return undistort_cube(img, p, face=out // 3), "5 faces"


def theta_from_radius(p: KBParams, r_norm: np.ndarray, theta_hi: float) -> np.ndarray:
    """Invert the KB curve on [0, theta_hi] by table lookup (curve must be monotonic there).
    Radii past the end of the table map to NaN."""
    t = np.linspace(0.0, theta_hi, 4000)
    r = radius_px(p, t)
    out = np.interp(r_norm, r, t, right=np.nan)
    return out
