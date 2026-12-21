"""TerraTwin — Sim2Real Gap Lab for Quadruped Robots (Pure Python Stdlib Core).

Implements deterministic procedural terrain generation, quadruped gait & Coulomb
traction physics, FIFO actuation latency, visual semantic perception confusion
under degraded lighting/sensor noise, online proprioceptive residual estimation,
CVaR risk-aware safety control, policy comparison (baseline / risk_aware / oracle),
Monte Carlo batch evaluation, and structured Domain Gap JSON report export.

Zero third-party dependencies — Python 3.9+ standard library only.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import math
import statistics
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Physical & Environment Constants (Shared exactly with index.html)
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"
GRAVITY = 9.81
DT = 0.05  # 20 Hz physics & control loop
MAX_EPISODE_TIME = 58.0
NOMINAL_MASS_KG = 15.0

GRID_COLS = 60
GRID_ROWS = 35
CELL_SIZE = 0.4  # meters per grid cell -> 24.0m x 14.0m proving ground
WORLD_WIDTH = GRID_COLS * CELL_SIZE
WORLD_HEIGHT = GRID_ROWS * CELL_SIZE

TERRAIN_NAMES: Tuple[str, ...] = ("flat", "grass", "gravel", "mud", "ice", "slope")
TERRAIN_INDEX: Dict[str, int] = {name: idx for idx, name in enumerate(TERRAIN_NAMES)}

TERRAIN_SPECS: Tuple[Dict[str, Any], ...] = (
    {
        "id": 0,
        "name": "flat",
        "label": "Flat Tarmac",
        "mu": 0.88,
        "drag": 0.03,
        "roughness": 0.03,
        "compliance": 0.02,
        "slope_rad": 0.0,
        "confusion_vuln": 0.85,
    },
    {
        "id": 1,
        "name": "grass",
        "label": "Turf Grass",
        "mu": 0.72,
        "drag": 0.08,
        "roughness": 0.10,
        "compliance": 0.08,
        "slope_rad": 0.0,
        "confusion_vuln": 0.95,
    },
    {
        "id": 2,
        "name": "gravel",
        "label": "Loose Gravel",
        "mu": 0.56,
        "drag": 0.14,
        "roughness": 0.24,
        "compliance": 0.14,
        "slope_rad": 0.0,
        "confusion_vuln": 1.00,
    },
    {
        "id": 3,
        "name": "mud",
        "label": "Wet Mud",
        "mu": 0.34,
        "drag": 0.28,
        "roughness": 0.22,
        "compliance": 0.38,
        "slope_rad": 0.0,
        "confusion_vuln": 1.12,
    },
    {
        "id": 4,
        "name": "ice",
        "label": "Black Ice",
        "mu": 0.14,
        "drag": 0.02,
        "roughness": 0.05,
        "compliance": 0.01,
        "slope_rad": 0.0,
        "confusion_vuln": 1.28,  # specular glare makes black ice deceptive
    },
    {
        "id": 5,
        "name": "slope",
        "label": "Steep Slope",
        "mu": 0.62,
        "drag": 0.10,
        "roughness": 0.19,
        "compliance": 0.06,
        "slope_rad": 0.31,  # ~17.8 degrees
        "confusion_vuln": 1.08,
    },
)

# Off-diagonal visual similarity weights: row = true class, col = confused class.
# Rows sum to 1.0 on off-diagonal entries (0.0 on diagonal).
CONFUSION_PRIOR: Tuple[Tuple[float, ...], ...] = (
    # flat   grass  gravel mud    ice    slope
    (0.00, 0.06, 0.28, 0.04, 0.48, 0.14),  # flat  -> ice/gravel under glare
    (0.16, 0.00, 0.24, 0.46, 0.04, 0.10),  # grass -> mud/gravel in low light
    (0.34, 0.12, 0.00, 0.20, 0.06, 0.28),  # gravel-> flat/slope/mud
    (0.26, 0.42, 0.20, 0.00, 0.08, 0.04),  # mud   -> grass/flat wet soil
    (0.66, 0.04, 0.12, 0.08, 0.00, 0.10),  # ice   -> flat (black-ice trap!)
    (0.40, 0.16, 0.28, 0.06, 0.10, 0.00),  # slope -> flat/gravel (poor shading)
)

GAIT_SPECS: Dict[str, Dict[str, Any]] = {
    "crawl": {
        "name": "crawl",
        "max_speed": 0.68,
        "accel_limit": 1.15,
        "turn_rate": 1.55,
        "duty_factor": 0.78,
        "stability_margin": 0.94,
        "impact_factor": 1.02,
        "recovery_rate": 1.65,
        "base_power": 52.0,
        "mech_cost": 32.0,
        "step_freq": 1.45,
        "phase_offsets": (0.0, 0.5, 0.25, 0.75),
    },
    "trot": {
        "name": "trot",
        "max_speed": 1.45,
        "accel_limit": 2.25,
        "turn_rate": 1.95,
        "duty_factor": 0.55,
        "stability_margin": 0.62,
        "impact_factor": 1.40,
        "recovery_rate": 0.95,
        "base_power": 64.0,
        "mech_cost": 25.5,
        "step_freq": 2.60,
        "phase_offsets": (0.0, 0.5, 0.5, 0.0),
    },
    "bound": {
        "name": "bound",
        "max_speed": 2.35,
        "accel_limit": 3.40,
        "turn_rate": 1.55,
        "duty_factor": 0.36,
        "stability_margin": 0.35,
        "impact_factor": 1.96,
        "recovery_rate": 0.48,
        "base_power": 88.0,
        "mech_cost": 39.0,
        "step_freq": 3.45,
        "phase_offsets": (0.0, 0.04, 0.5, 0.54),
    },
}

TERRAIN_PRESETS: Dict[str, Dict[str, Any]] = {
    "mixed": {
        "label": "Mixed Proving Ground",
        "weights": {"grass": 3, "gravel": 3, "mud": 3, "ice": 2, "slope": 3},
        "base_mix": "balanced",
    },
    "alpine": {
        "label": "Alpine Ice & Slope",
        "weights": {"grass": 1, "gravel": 2, "mud": 1, "ice": 5, "slope": 4},
        "base_mix": "gravel_heavy",
    },
    "quarry": {
        "label": "Muddy Quarry",
        "weights": {"grass": 1, "gravel": 4, "mud": 5, "ice": 1, "slope": 3},
        "base_mix": "gravel_heavy",
    },
    "black_ice": {
        "label": "Urban Black Ice",
        "weights": {"grass": 1, "gravel": 1, "mud": 2, "ice": 5, "slope": 1},
        "base_mix": "flat_heavy",
    },
}

POLICIES: Tuple[str, ...] = ("baseline", "risk_aware", "oracle")


# ---------------------------------------------------------------------------
# Deterministic PRNG (Mulberry32 — exact 32-bit parity with JavaScript)
# ---------------------------------------------------------------------------


def _imul32(a: int, b: int) -> int:
    """Emulate JavaScript Math.imul (32-bit wrapping multiplication)."""
    return ((a & 0xFFFFFFFF) * (b & 0xFFFFFFFF)) & 0xFFFFFFFF


def derive_seed(master_seed: int, index: int, salt: int = 0) -> int:
    """Deterministically hash (master_seed, index, salt) into a 32-bit uint."""
    x = (
        (master_seed & 0xFFFFFFFF)
        ^ _imul32((index + 1) & 0xFFFFFFFF, 0x9E3779B1)
        ^ _imul32(salt & 0xFFFFFFFF, 0x85EBCA6B)
    ) & 0xFFFFFFFF
    x = _imul32(x ^ (x >> 16), 0x7FEB352D)
    x = _imul32(x ^ (x >> 15), 0x846CA68B)
    return (x ^ (x >> 16)) & 0xFFFFFFFF


class SeededRNG:
    """Mulberry32 PRNG producing identical float streams in Python and JS."""

    __slots__ = ("state",)

    def __init__(self, seed: int) -> None:
        self.state: int = int(seed) & 0xFFFFFFFF

    def next_u32(self) -> int:
        self.state = (self.state + 0x6D2B79F5) & 0xFFFFFFFF
        t = self.state
        t = _imul32(t ^ (t >> 15), t | 1)
        t = (t ^ ((t + _imul32(t ^ (t >> 7), t | 61)) & 0xFFFFFFFF)) & 0xFFFFFFFF
        return (t ^ (t >> 14)) & 0xFFFFFFFF

    def random(self) -> float:
        return self.next_u32() / 4294967296.0

    def uniform(self, low: float, high: float) -> float:
        return low + (high - low) * self.random()

    def gauss(self, mean: float = 0.0, std: float = 1.0) -> float:
        u1 = max(1e-12, self.random())
        u2 = self.random()
        z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
        return mean + std * z


def clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def wrap_angle(angle: float) -> float:
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


# ---------------------------------------------------------------------------
# Configuration Dataclasses
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class DomainRandomization:
    """Sim2Real domain shift parameters."""

    friction_noise: float = 0.28  # [0.0, 1.0] friction shift & spatial scatter
    sensor_noise: float = 0.24    # [0.0, 1.0] IMU / odometry / visual jitter
    latency_ms: float = 90.0      # [0.0, 250.0] control + perception delay
    mass_scale: float = 1.18      # [0.70, 1.60] payload multiplier on 15 kg base
    lighting: float = 0.45        # [0.05, 1.0] illumination (1.0 = bright sim)

    def to_dict(self) -> Dict[str, float]:
        return {
            "friction_noise": round(float(self.friction_noise), 4),
            "sensor_noise": round(float(self.sensor_noise), 4),
            "latency_ms": round(float(self.latency_ms), 2),
            "mass_scale": round(float(self.mass_scale), 4),
            "lighting": round(float(self.lighting), 4),
        }

    @classmethod
    def nominal_sim(cls) -> "DomainRandomization":
        return cls(
            friction_noise=0.0,
            sensor_noise=0.0,
            latency_ms=0.0,
            mass_scale=1.0,
            lighting=1.0,
        )


# ---------------------------------------------------------------------------
# Procedural 2D Value Noise & Terrain World
# ---------------------------------------------------------------------------


def _build_value_noise_grid(
    rng: SeededRNG, w: int, h: int
) -> List[List[float]]:
    return [[rng.random() for _ in range(w + 1)] for _ in range(h + 1)]


def _sample_value_noise(grid: List[List[float]], x: float, y: float) -> float:
    h = len(grid) - 1
    w = len(grid[0]) - 1
    gx = clamp(x, 0.0, float(w) - 1e-6)
    gy = clamp(y, 0.0, float(h) - 1e-6)
    x0 = int(gx)
    y0 = int(gy)
    tx = gx - x0
    ty = gy - y0
    # Smoothstep interpolation
    ux = tx * tx * (3.0 - 2.0 * tx)
    uy = ty * ty * (3.0 - 2.0 * ty)
    v00 = grid[y0][x0]
    v10 = grid[y0][x0 + 1]
    v01 = grid[y0 + 1][x0]
    v11 = grid[y0 + 1][x0 + 1]
    a = v00 + (v10 - v00) * ux
    b = v01 + (v11 - v01) * ux
    return a + (b - a) * uy


class TerrainWorld:
    """Procedural 2D terrain grid with real physical properties & waypoints."""

    def __init__(
        self,
        seed: int,
        dr: DomainRandomization,
        preset: str = "mixed",
    ) -> None:
        self.seed = int(seed) & 0xFFFFFFFF
        self.dr = dr
        self.preset = preset if preset in TERRAIN_PRESETS else "mixed"
        self.cols = GRID_COLS
        self.rows = GRID_ROWS
        self.cell_size = CELL_SIZE
        self.width = WORLD_WIDTH
        self.height = WORLD_HEIGHT

        n_cells = self.cols * self.rows
        self.terrain_ids: List[int] = [0] * n_cells
        self.base_mu: List[float] = [0.88] * n_cells
        self.real_mu: List[float] = [0.88] * n_cells
        self.drag: List[float] = [0.03] * n_cells
        self.roughness: List[float] = [0.03] * n_cells
        self.compliance: List[float] = [0.02] * n_cells
        self.slope_gx: List[float] = [0.0] * n_cells
        self.slope_gy: List[float] = [0.0] * n_cells
        self.elevation: List[float] = [0.0] * n_cells
        # Spatially correlated visual appearance bias per cell x class (for realism)
        self.visual_bias: List[List[float]] = [[0.0] * 6 for _ in range(n_cells)]

        self.start: Tuple[float, float] = (2.0, self.height * 0.5)
        self.goal: Tuple[float, float] = (self.width - 2.0, self.height * 0.5)
        self.waypoints: List[Tuple[float, float]] = []

        self._generate()

    def _generate(self) -> None:
        rng = SeededRNG(derive_seed(self.seed, 0, 101))
        preset_cfg = TERRAIN_PRESETS[self.preset]

        # Generate waypoints with gentle S-curve forcing cornering across terrain
        sign = 1.0 if rng.random() < 0.5 else -1.0
        off1 = sign * rng.uniform(1.6, 3.2)
        off2 = -sign * rng.uniform(1.6, 3.2)
        self.waypoints = [
            (8.4, clamp(self.height * 0.5 + off1, 2.4, self.height - 2.4)),
            (15.6, clamp(self.height * 0.5 + off2, 2.4, self.height - 2.4)),
            self.goal,
        ]

        # Multi-octave noise fields
        coarse_n = _build_value_noise_grid(rng, 10, 6)
        fine_n = _build_value_noise_grid(rng, 24, 14)
        warp_x = _build_value_noise_grid(rng, 10, 6)
        warp_y = _build_value_noise_grid(rng, 10, 6)
        fric_n = _build_value_noise_grid(rng, 12, 7)
        vis_grids = [_build_value_noise_grid(rng, 14, 8) for _ in range(6)]

        # Create organic patches along and around the corridor
        patches: List[Dict[str, Any]] = []
        weights = preset_cfg["weights"]
        # Ensure representative hazard patches distributed across corridor bands
        patch_pool: List[int] = []
        for t_name, count in weights.items():
            t_id = TERRAIN_INDEX[t_name]
            for _ in range(count):
                patch_pool.append(t_id)

        # Deterministic Fisher-Yates shuffle
        for i in range(len(patch_pool) - 1, 0, -1):
            j = int(rng.random() * (i + 1))
            patch_pool[i], patch_pool[j] = patch_pool[j], patch_pool[i]

        n_patches = len(patch_pool)
        for idx, t_id in enumerate(patch_pool):
            # Stratify horizontally across proving ground corridor [3.8, 20.4]
            band_t = (idx + rng.uniform(0.15, 0.85)) / max(1, n_patches)
            cx = 3.8 + band_t * (self.width - 7.6)
            # Bias ~65% of patches near the proving-ground waypoint corridor
            if rng.random() < 0.68:
                # Interpolate corridor y at cx
                cy_ref = self._corridor_y(cx)
                cy = clamp(cy_ref + rng.uniform(-2.6, 2.6), 1.6, self.height - 1.6)
            else:
                cy = rng.uniform(1.5, self.height - 1.5)
            rx = rng.uniform(1.15, 2.05)
            ry = rng.uniform(1.05, 1.85)
            ang = rng.uniform(0.0, math.pi)
            slope_dir = rng.uniform(0.0, 2.0 * math.pi)
            slope_strength = rng.uniform(0.24, 0.36) if t_id == 5 else 0.0
            patches.append(
                {
                    "terrain_id": t_id,
                    "cx": cx,
                    "cy": cy,
                    "rx": rx,
                    "ry": ry,
                    "cos_a": math.cos(ang),
                    "sin_a": math.sin(ang),
                    "slope_gx": math.cos(slope_dir) * slope_strength,
                    "slope_gy": math.sin(slope_dir) * slope_strength,
                }
            )

        base_mix = preset_cfg["base_mix"]
        f_noise = clamp(self.dr.friction_noise, 0.0, 1.0)
        # Global episode friction drift bias under domain shift (wet/dusty reality)
        global_mu_bias = rng.gauss(-0.14 * f_noise, 0.10 * f_noise) if f_noise > 0.0 else 0.0

        for r in range(self.rows):
            wy = (r + 0.5) * self.cell_size
            ny_c = (r / max(1, self.rows - 1)) * 6.0
            ny_f = (r / max(1, self.rows - 1)) * 14.0
            ny_fr = (r / max(1, self.rows - 1)) * 7.0
            ny_v = (r / max(1, self.rows - 1)) * 8.0
            for c in range(self.cols):
                wx = (c + 0.5) * self.cell_size
                nx_c = (c / max(1, self.cols - 1)) * 10.0
                nx_f = (c / max(1, self.cols - 1)) * 24.0
                nx_fr = (c / max(1, self.cols - 1)) * 12.0
                nx_v = (c / max(1, self.cols - 1)) * 14.0

                idx = r * self.cols + c
                nc = _sample_value_noise(coarse_n, nx_c, ny_c)
                nf = _sample_value_noise(fine_n, nx_f, ny_f)
                n_val = 0.72 * nc + 0.28 * nf

                # Domain-warped coordinates for organic patch contours
                dw_x = wx + (_sample_value_noise(warp_x, nx_c, ny_c) - 0.5) * 1.4
                dw_y = wy + (_sample_value_noise(warp_y, nx_c, ny_c) - 0.5) * 1.4

                # Background surface
                if base_mix == "flat_heavy":
                    t_id = 0 if n_val < 0.76 else (1 if n_val < 0.90 else 2)
                elif base_mix == "gravel_heavy":
                    t_id = 0 if n_val < 0.34 else (2 if n_val < 0.74 else 1)
                else:
                    t_id = 0 if n_val < 0.46 else (1 if n_val < 0.80 else 2)

                sgx = (_sample_value_noise(coarse_n, nx_c + 0.2, ny_c) - nc) * 0.08
                sgy = (_sample_value_noise(coarse_n, nx_c, ny_c + 0.2) - nc) * 0.08
                elev = (nc - 0.5) * 0.55

                # Apply terrain patches (later patches override when inside ellipse)
                for p in patches:
                    dx = dw_x - p["cx"]
                    dy = dw_y - p["cy"]
                    lx = dx * p["cos_a"] + dy * p["sin_a"]
                    ly = -dx * p["sin_a"] + dy * p["cos_a"]
                    d2 = (lx * lx) / (p["rx"] * p["rx"]) + (ly * ly) / (p["ry"] * p["ry"])
                    if d2 <= 1.0:
                        t_id = p["terrain_id"]
                        if t_id == 5:
                            falloff = 0.55 + 0.45 * (1.0 - d2)
                            sgx = p["slope_gx"] * falloff
                            sgy = p["slope_gy"] * falloff
                            elev += (1.0 - d2) * 1.15
                        else:
                            sgx *= 0.35
                            sgy *= 0.35

                # Keep start and goal staging pads flat and safe
                if (
                    math.hypot(wx - self.start[0], wy - self.start[1]) < 1.65
                    or math.hypot(wx - self.goal[0], wy - self.goal[1]) < 1.45
                ):
                    t_id = 0
                    sgx = 0.0
                    sgy = 0.0

                spec = TERRAIN_SPECS[t_id]
                micro = (nf - 0.5) * 0.05
                b_mu = clamp(spec["mu"] + micro, 0.08, 1.05)

                # Spatial + micro real-world friction domain randomization
                if f_noise > 0.0:
                    spatial_delta = (_sample_value_noise(fric_n, nx_fr, ny_fr) - 0.5) * 2.0
                    # Correlated slick zones + micro variation + global shift
                    r_mu = b_mu * (
                        1.0
                        + global_mu_bias
                        + spatial_delta * 0.58 * f_noise
                        + (nf - 0.5) * 0.24 * f_noise
                    )
                    r_mu = clamp(r_mu, 0.06, 1.12)
                else:
                    r_mu = b_mu

                self.terrain_ids[idx] = t_id
                self.base_mu[idx] = b_mu
                self.real_mu[idx] = r_mu
                self.drag[idx] = spec["drag"]
                self.roughness[idx] = spec["roughness"] * (0.88 + 0.24 * nf)
                self.compliance[idx] = spec["compliance"]
                self.slope_gx[idx] = sgx
                self.slope_gy[idx] = sgy
                self.elevation[idx] = elev
                self.visual_bias[idx] = [
                    (_sample_value_noise(vis_grids[k], nx_v, ny_v) - 0.5) * 1.35
                    for k in range(6)
                ]

    def _corridor_y(self, x: float) -> float:
        pts = [self.start] + self.waypoints
        for i in range(len(pts) - 1):
            x0, y0 = pts[i]
            x1, y1 = pts[i + 1]
            if x0 <= x <= x1:
                t = (x - x0) / max(1e-6, x1 - x0)
                return y0 + (y1 - y0) * t
        return self.height * 0.5

    def cell_index(self, x: float, y: float) -> int:
        c = int(clamp(x / self.cell_size, 0.0, self.cols - 1.0))
        r = int(clamp(y / self.cell_size, 0.0, self.rows - 1.0))
        return r * self.cols + c

    def sample_cell(self, x: float, y: float) -> Dict[str, Any]:
        idx = self.cell_index(x, y)
        return {
            "idx": idx,
            "terrain_id": self.terrain_ids[idx],
            "terrain_name": TERRAIN_NAMES[self.terrain_ids[idx]],
            "base_mu": self.base_mu[idx],
            "real_mu": self.real_mu[idx],
            "drag": self.drag[idx],
            "roughness": self.roughness[idx],
            "compliance": self.compliance[idx],
            "slope_gx": self.slope_gx[idx],
            "slope_gy": self.slope_gy[idx],
            "slope_mag": math.hypot(self.slope_gx[idx], self.slope_gy[idx]),
            "elevation": self.elevation[idx],
        }

    def terrain_distribution(self) -> Dict[str, float]:
        counts = [0] * 6
        for t_id in self.terrain_ids:
            counts[t_id] += 1
        total = max(1, len(self.terrain_ids))
        return {TERRAIN_NAMES[i]: round(counts[i] / total, 4) for i in range(6)}


# ---------------------------------------------------------------------------
# Semantic Perception Confusion Model
# ---------------------------------------------------------------------------


def perceive_terrain(
    world: TerrainWorld,
    x: float,
    y: float,
    speed: float,
    dr: DomainRandomization,
    rng: Optional[SeededRNG] = None,
) -> Dict[str, Any]:
    """Simulate onboard camera/LiDAR semantic terrain segmentation.

    Under degraded lighting, sensor noise, and motion blur, produces a
    calibrated 6-class posterior probability vector with physically realistic
    confusion patterns (e.g. black ice -> flat tarmac, wet mud -> grass).
    """
    idx = world.cell_index(x, y)
    true_id = world.terrain_ids[idx]
    spec = TERRAIN_SPECS[true_id]
    vuln = spec["confusion_vuln"]

    darkness = clamp(1.0 - dr.lighting, 0.0, 1.0)
    s_noise = clamp(dr.sensor_noise, 0.0, 1.0)
    motion_blur = clamp(abs(speed) / 2.6, 0.0, 1.0)

    severity = clamp(
        0.68 * darkness
        + 0.30 * s_noise
        + 0.15 * motion_blur * (0.22 + 0.78 * darkness),
        0.0,
        1.0,
    )

    # Compute logits for all 6 classes (sharp confident posterior in bright nominal sim;
    # degrades smoothly into structured confusion & elevated entropy under low light/noise)
    v_bias = world.visual_bias[idx]
    prior_row = CONFUSION_PRIOR[true_id]
    logits = [0.0] * 6
    true_logit = 5.4 * (1.0 - 0.84 * severity * vuln)
    logits[true_id] = true_logit

    for j in range(6):
        if j == true_id:
            if rng is not None and s_noise > 0.0:
                logits[j] += rng.gauss(0.0, 0.45 * s_noise)
            continue
        # Confusion logit increases with visual similarity, darkness, & spatial patch bias
        conf_drive = 4.6 * severity * vuln * (1.85 * prior_row[j])
        spatial_term = v_bias[j] * (0.04 + 2.15 * severity)
        frame_jitter = (
            rng.gauss(0.0, 0.55 * s_noise + 0.24 * severity)
            if (rng is not None and (s_noise > 0.0 or severity > 0.05))
            else 0.0
        )
        logits[j] = conf_drive + spatial_term + frame_jitter

    # Calibrated temperature scaling under degraded visibility / sensor noise
    temp = 1.0 + 1.15 * severity
    m_logit = max(logits)
    exps = [math.exp((v - m_logit) / temp) for v in logits]
    z = sum(exps)
    probs = [e / z for e in exps]

    # Argmax predicted class
    pred_id = 0
    best_p = probs[0]
    for j in range(1, 6):
        if probs[j] > best_p:
            best_p = probs[j]
            pred_id = j

    # Normalized Shannon entropy in [0, 1]
    ent = 0.0
    for p in probs:
        if p > 1e-12:
            ent -= p * math.log(p)
    norm_entropy = clamp(ent / math.log(6.0), 0.0, 1.0)

    # Posterior expected physical properties & friction uncertainty
    exp_mu = sum(probs[j] * TERRAIN_SPECS[j]["mu"] for j in range(6))
    var_mu = sum(
        probs[j] * ((TERRAIN_SPECS[j]["mu"] - exp_mu) ** 2) for j in range(6)
    )
    std_mu = math.sqrt(max(0.0, var_mu))
    exp_rough = sum(probs[j] * TERRAIN_SPECS[j]["roughness"] for j in range(6))
    exp_comp = sum(probs[j] * TERRAIN_SPECS[j]["compliance"] for j in range(6))
    exp_slope = sum(
        probs[j] * math.sin(TERRAIN_SPECS[j]["slope_rad"]) for j in range(6)
    )

    return {
        "true_id": true_id,
        "pred_id": pred_id,
        "probs": probs,
        "confidence": best_p,
        "entropy": norm_entropy,
        "expected_mu": exp_mu,
        "std_mu": std_mu,
        "expected_roughness": exp_rough,
        "expected_compliance": exp_comp,
        "expected_slope": exp_slope,
        "severity": severity,
    }


# ---------------------------------------------------------------------------
# Policies & Risk-Aware Safety Controller
# ---------------------------------------------------------------------------


def _select_lookahead_target(
    x: float,
    y: float,
    waypoints: Sequence[Tuple[float, float]],
    wp_idx: int,
) -> Tuple[int, float, float, float]:
    """Advance active waypoint if close and return target point + distance."""
    while wp_idx < len(waypoints) - 1:
        wx, wy = waypoints[wp_idx]
        if math.hypot(wx - x, wy - y) < 1.55:
            wp_idx += 1
        else:
            break
    tx, ty = waypoints[wp_idx]
    dist = math.hypot(tx - x, ty - y)
    return wp_idx, tx, ty, dist


class QuadrupedSimulator:
    """Single-episode deterministic physics & controller simulator."""

    def __init__(
        self,
        world: TerrainWorld,
        policy: str = "risk_aware",
        episode_seed: int = 42,
        manual_gait: Optional[str] = None,
        record_trace: bool = False,
    ) -> None:
        if policy not in POLICIES:
            raise ValueError(f"Unknown policy '{policy}'. Expected one of {POLICIES}")
        if manual_gait is not None and manual_gait not in GAIT_SPECS:
            raise ValueError(f"Unknown manual_gait '{manual_gait}'")

        self.world = world
        self.dr = world.dr
        self.policy = policy
        self.manual_gait = manual_gait
        self.record_trace = record_trace
        self.rng = SeededRNG(derive_seed(episode_seed, 0, 777))

        # Robot physical state
        self.x: float = world.start[0]
        self.y: float = world.start[1]
        first_wp = world.waypoints[0]
        self.theta: float = math.atan2(first_wp[1] - self.y, first_wp[0] - self.x)
        self.v: float = 0.0
        self.v_lat: float = 0.0
        self.omega: float = 0.0
        self.instability: float = 0.0
        self.slip_ratio: float = 0.0
        self.gait: str = manual_gait if manual_gait else "trot"
        self.gait_phase: float = 0.0
        self.time: float = 0.0
        self.energy_j: float = 0.0
        self.distance_m: float = 0.0
        self.wp_idx: int = 0

        # Online world-model & safety controller state
        self.mu_residual_est: float = 0.0
        self.risk_score: float = 0.0
        self.est_mu: float = 0.85
        self.last_perception: Dict[str, Any] = perceive_terrain(
            self.world, self.x, self.y, 0.0, self.dr, None
        )

        # Real FIFO actuation/control latency buffer
        self.delay_steps: int = max(0, int(round(self.dr.latency_ms / (DT * 1000.0))))
        self.cmd_queue: List[Tuple[float, float, str]] = [
            (0.0, 0.0, self.gait) for _ in range(self.delay_steps)
        ]

        # Telemetry & outcome metrics
        self.status: str = "running"  # running | success | fell | timeout | out_of_bounds
        self.fall_terrain: Optional[str] = None
        self.steps: int = 0
        self.peak_risk: float = 0.0
        self.peak_instability: float = 0.0
        self.sum_slip: float = 0.0
        self.sum_risk: float = 0.0
        self.perception_total: int = 0
        self.perception_correct: int = 0
        self.confusion_counts: List[List[int]] = [[0] * 6 for _ in range(6)]
        self.gait_steps: Dict[str, int] = {"crawl": 0, "trot": 0, "bound": 0}
        self.trace: List[Dict[str, Any]] = []

    def _compute_control(
        self,
        obs_x: float,
        obs_y: float,
        obs_theta: float,
        obs_v: float,
        obs_slip: float,
        obs_instab: float,
        obs_slope: float,
    ) -> Tuple[float, float, str, float, float]:
        """Compute (cmd_v, cmd_omega, cmd_gait, risk_score, est_mu) for active policy."""
        self.wp_idx, tx, ty, _ = _select_lookahead_target(
            obs_x, obs_y, self.world.waypoints, self.wp_idx
        )
        base_heading = math.atan2(ty - obs_y, tx - obs_x)
        err = wrap_angle(base_heading - obs_theta)

        # Current semantic perception (always computed for perception telemetry)
        p_now = perceive_terrain(self.world, self.x, self.y, self.v, self.dr, self.rng)
        self.last_perception = p_now
        self.perception_total += 1
        if p_now["pred_id"] == p_now["true_id"]:
            self.perception_correct += 1
        self.confusion_counts[p_now["true_id"]][p_now["pred_id"]] += 1

        if self.policy == "baseline":
            return self._policy_baseline(obs_x, obs_y, obs_theta, err, p_now)
        if self.policy == "oracle":
            return self._policy_oracle(err)
        return self._policy_risk_aware(
            obs_x, obs_y, obs_theta, obs_v, obs_slip, obs_instab, obs_slope, err, p_now
        )

    def _policy_baseline(
        self,
        obs_x: float,
        obs_y: float,
        obs_theta: float,
        err: float,
        p_now: Dict[str, Any],
    ) -> Tuple[float, float, str, float, float]:
        """Nominal sim-trained policy: blind argmax perception, aggressive gait."""
        fx, fy = math.cos(obs_theta), math.sin(obs_theta)
        p_ahead = perceive_terrain(
            self.world,
            obs_x + fx * 1.1,
            obs_y + fy * 1.1,
            self.v,
            self.dr,
            self.rng,
        )

        # Blindly trusts argmax predicted classes as nominal friction
        pred_now = p_now["pred_id"]
        pred_ahead = p_ahead["pred_id"]
        mu_now = TERRAIN_SPECS[pred_now]["mu"]
        mu_ahead = TERRAIN_SPECS[pred_ahead]["mu"]
        est_mu = min(mu_now, mu_ahead)

        # Nominal sim risk estimate (ignores entropy, slip residual, latency)
        risk = clamp((0.72 - est_mu) / 0.62, 0.0, 1.0)

        if self.manual_gait:
            gait = self.manual_gait
        else:
            if est_mu >= 0.82 and abs(err) < 0.44:
                gait = "bound"
            elif est_mu >= 0.42:
                gait = "trot"
            else:
                gait = "crawl"

        gspec = GAIT_SPECS[gait]
        turn_slow = 1.0 / (1.0 + 0.45 * abs(err))
        cmd_v = gspec["max_speed"] * 0.96 * turn_slow
        cmd_omega = clamp(2.45 * err, -gspec["turn_rate"], gspec["turn_rate"])
        return cmd_v, cmd_omega, gait, risk, est_mu

    def _policy_risk_aware(
        self,
        obs_x: float,
        obs_y: float,
        obs_theta: float,
        obs_v: float,
        obs_slip: float,
        obs_instab: float,
        obs_slope: float,
        err: float,
        p_now: Dict[str, Any],
    ) -> Tuple[float, float, str, float, float]:
        """TerraTwin Safety Controller: distributional perception + proprioceptive
        residual adaptation + latency preview + hysteresis gait switching."""
        # 1. Online proprioceptive Sim2Real friction residual estimator
        # Unexpected slip or instability spikes residual quickly, decays smoothly
        anomaly = max(0.0, obs_slip - 0.07) * 1.25 + max(0.0, obs_instab - 0.15) * 0.90
        if anomaly > self.mu_residual_est:
            self.mu_residual_est += (anomaly - self.mu_residual_est) * 0.58
        else:
            self.mu_residual_est *= math.exp(-DT / 1.8)
        self.mu_residual_est = clamp(self.mu_residual_est, 0.0, 1.0)

        # 2. Latency-extended lookahead perception preview along heading
        lat_s = self.dr.latency_ms / 1000.0
        extra_look = max(0.0, obs_v) * (lat_s * 2.0)
        look_dists = (0.55, 1.15 + extra_look * 0.5, 1.75 + extra_look)

        fx, fy = math.cos(obs_theta), math.sin(obs_theta)
        samples = [p_now]
        for d in look_dists:
            samples.append(
                perceive_terrain(
                    self.world,
                    obs_x + fx * d,
                    obs_y + fy * d,
                    obs_v,
                    self.dr,
                    self.rng,
                )
            )

        # 3. Distributional lower-confidence-bound (CVaR-like) friction & hazard estimate
        min_vis_mu = 1.0
        max_entropy = 0.0
        max_rough_comp = 0.0
        max_slope = obs_slope
        max_ice_prob = 0.0
        for s in samples:
            # Penalize posterior friction spread, epistemic entropy, & ice tail probability
            p_ice = s["probs"][4]
            p_mud = s["probs"][3]
            ent_pen = max(0.0, s["entropy"] - 0.16)
            lcb_mu = s["expected_mu"] - 0.86 * s["std_mu"] - 0.20 * ent_pen - 0.14 * p_ice - 0.05 * p_mud
            if lcb_mu < min_vis_mu:
                min_vis_mu = lcb_mu
            if s["entropy"] > max_entropy:
                max_entropy = s["entropy"]
            if p_ice > max_ice_prob:
                max_ice_prob = p_ice
            rc = s["expected_roughness"] + 0.85 * s["expected_compliance"]
            if rc > max_rough_comp:
                max_rough_comp = rc
            if s["expected_slope"] > max_slope:
                max_slope = s["expected_slope"]

        # Fuse visual LCB friction with online proprioceptive residual
        est_mu = clamp(min_vis_mu - 0.56 * self.mu_residual_est, 0.08, 1.0)

        # 4. Local hazard-aware steering nudge (evaluates 3 candidate corridors)
        best_steer_offset = 0.0
        if abs(err) < 0.75:
            best_cost = 1e9
            for off in (0.0, -0.34, 0.34):
                cand_ang = obs_theta + err + off
                cx = obs_x + math.cos(cand_ang) * 1.85
                cy = obs_y + math.sin(cand_ang) * 1.85
                if cx < 1.0 or cx > self.world.width - 1.0 or cy < 1.0 or cy > self.world.height - 1.0:
                    continue
                pc = perceive_terrain(self.world, cx, cy, obs_v, self.dr, None)
                c_mu = pc["expected_mu"] - 0.75 * pc["std_mu"]
                c_haz = (
                    clamp((0.62 - c_mu) / 0.52, 0.0, 1.0)
                    + 0.75 * pc["expected_slope"]
                    + 0.55 * pc["expected_compliance"]
                )
                cost = 0.56 * abs(off) + 0.56 * c_haz
                if cost < best_cost:
                    best_cost = cost
                    best_steer_offset = off

        eff_err = wrap_angle(err + best_steer_offset)

        # 5. Composite Risk Score R_t in [0, 1]
        r_traction = clamp((0.60 - est_mu) / 0.48, 0.0, 1.0)
        r_entropy = clamp((max_entropy - 0.18) / 0.58, 0.0, 1.0)
        r_terrain = clamp((max_rough_comp - 0.15) * 1.45 + max_slope * 1.75, 0.0, 1.0)
        r_dynamic = clamp(
            obs_instab * 1.25 + obs_slip * 0.80 + self.mu_residual_est * 0.78,
            0.0,
            1.0,
        )
        r_latency = clamp((self.dr.latency_ms / 220.0) * (max(0.0, obs_v) / 1.9), 0.0, 1.0)

        risk = (
            0.38 * r_traction
            + 0.22 * r_entropy
            + 0.15 * r_terrain
            + 0.26 * r_dynamic
            + 0.12 * r_latency
        )
        # Hard safety barriers for detected ice risk / imminent instability
        risk = max(
            risk,
            0.90 * obs_instab,
            0.84 * clamp((0.28 - est_mu) / 0.20, 0.0, 1.0),
            0.78 * self.mu_residual_est,
            0.68 * clamp((max_ice_prob - 0.26) / 0.35, 0.0, 1.0),
        )
        risk = clamp(risk, 0.0, 1.0)

        # 6. Hysteresis Gait Switching (Bound on clean open, Trot workhorse, Crawl on hazards)
        if self.manual_gait:
            gait = self.manual_gait
        else:
            cur = self.gait
            if cur == "crawl":
                if risk < 0.45 and obs_instab < 0.22 and self.mu_residual_est < 0.26 and est_mu > 0.30:
                    gait = "trot"
                else:
                    gait = "crawl"
            elif cur == "bound":
                if risk > 0.58 or obs_instab > 0.26 or est_mu < 0.30:
                    gait = "crawl"
                elif risk > 0.28 or abs(eff_err) > 0.38 or max_entropy > 0.42 or self.dr.latency_ms > 140.0:
                    gait = "trot"
                else:
                    gait = "bound"
            else:  # trot
                if risk >= 0.58 or obs_instab >= 0.30 or est_mu < 0.27:
                    gait = "crawl"
                elif (
                    risk <= 0.20
                    and est_mu >= 0.58
                    and abs(eff_err) < 0.32
                    and obs_instab < 0.12
                    and max_entropy < 0.32
                    and self.dr.latency_ms < 120.0
                ):
                    gait = "bound"
                else:
                    gait = "trot"

        gspec = GAIT_SPECS[gait]

        # 7. Latency-damped steering & traction-envelope speed adaptation
        k_steer = 2.05 / (1.0 + 1.55 * (self.dr.latency_ms / 250.0))
        cmd_omega = clamp(k_steer * eff_err, -gspec["turn_rate"], gspec["turn_rate"])

        v_fric = math.sqrt(max(0.08, est_mu) * GRAVITY * 0.54 / (0.45 + 0.85 * abs(cmd_omega)))
        v_risk = gspec["max_speed"] * clamp(1.12 - 0.68 * risk, 0.52, 0.96)
        v_turn = gspec["max_speed"] / (
            1.0 + (0.62 + 0.85 * (self.dr.latency_ms / 220.0)) * abs(eff_err)
        )
        min_progress_v = 0.44 if gait == "crawl" else 0.68
        cmd_v = clamp(min(gspec["max_speed"], v_fric, v_risk, v_turn), min_progress_v, gspec["max_speed"])
        if obs_instab > 0.58:
            cmd_v = min(cmd_v, 0.34)
        return cmd_v, cmd_omega, gait, risk, est_mu

    def _policy_oracle(
        self, err: float
    ) -> Tuple[float, float, str, float, float]:
        """Privileged ground-truth upper-bound policy (noiseless terrain & state)."""
        # Ground-truth local hazard steering bias
        best_off = 0.0
        if abs(err) < 0.75:
            best_cost = 1e9
            for off in (0.0, -0.38, 0.38):
                cand_ang = self.theta + err + off
                cx = self.x + math.cos(cand_ang) * 1.85
                cy = self.y + math.sin(cand_ang) * 1.85
                if cx < 1.0 or cx > self.world.width - 1.0 or cy < 1.0 or cy > self.world.height - 1.0:
                    continue
                sc = self.world.sample_cell(cx, cy)
                c_haz = clamp((0.62 - sc["real_mu"]) / 0.52, 0.0, 1.0) + 0.85 * sc["slope_mag"] + 0.60 * sc["compliance"]
                cost = 0.48 * abs(off) + 0.66 * c_haz
                if cost < best_cost:
                    best_cost = cost
                    best_off = off

        eff_err = wrap_angle(err + best_off)

        # Sample lookahead along both current heading and steered trajectory
        fx, fy = math.cos(self.theta), math.sin(self.theta)
        steer_ang = self.theta + clamp(eff_err, -0.48, 0.48)
        sx, sy = math.cos(steer_ang), math.sin(steer_ang)
        lat_s = self.dr.latency_ms / 1000.0
        extra_look = max(0.0, self.v) * (lat_s * 2.5)
        cells = [
            self.world.sample_cell(self.x, self.y),
            self.world.sample_cell(self.x + fx * 0.55, self.y + fy * 0.55),
            self.world.sample_cell(self.x + sx * (1.10 + extra_look * 0.5), self.y + sy * (1.10 + extra_look * 0.5)),
            self.world.sample_cell(self.x + sx * (1.75 + extra_look), self.y + sy * (1.75 + extra_look)),
        ]

        true_min_mu = min(c["real_mu"] for c in cells)
        true_max_slope = max(c["slope_mag"] for c in cells)
        true_max_rc = max(c["roughness"] + 0.85 * c["compliance"] * self.dr.mass_scale for c in cells)

        # True analytical risk score
        r_fric = clamp((0.62 - true_min_mu) / 0.52, 0.0, 1.0)
        r_terr = clamp((true_max_rc - 0.14) * 1.4 + true_max_slope * 1.85, 0.0, 1.0)
        r_dyn = clamp(self.instability * 1.25 + self.slip_ratio * 0.65, 0.0, 1.0)
        r_mass = clamp((self.dr.mass_scale - 1.0) * 0.35, 0.0, 0.28)
        risk = clamp(
            max(0.45 * r_fric + 0.24 * r_terr + 0.28 * r_dyn + r_mass, 0.88 * self.instability),
            0.0,
            1.0,
        )

        if self.manual_gait:
            gait = self.manual_gait
        else:
            if (
                true_min_mu < 0.28
                or true_max_slope > 0.26
                or true_max_rc > 0.44
                or self.instability > 0.22
            ):
                gait = "crawl"
            elif (
                true_min_mu > 0.68
                and true_max_slope < 0.07
                and true_max_rc < 0.15
                and abs(eff_err) < 0.30
                and self.instability < 0.08
                and self.dr.latency_ms < 120.0
            ):
                gait = "bound"
            else:
                gait = "trot"

        gspec = GAIT_SPECS[gait]
        k_steer = 2.05 / (1.0 + 1.55 * (self.dr.latency_ms / 250.0))
        cmd_omega = clamp(k_steer * eff_err, -gspec["turn_rate"], gspec["turn_rate"])

        mass_factor = 1.0 / math.sqrt(max(0.7, self.dr.mass_scale))
        v_fric = math.sqrt(max(0.08, true_min_mu) * GRAVITY * 0.62 / (0.42 + 0.82 * abs(cmd_omega))) * mass_factor
        v_turn = gspec["max_speed"] / (1.0 + (0.55 + 0.80 * (self.dr.latency_ms / 220.0)) * abs(eff_err))
        v_slope = gspec["max_speed"] * clamp(1.0 - 1.15 * true_max_slope, 0.52, 1.0)
        min_v = 0.48 if gait == "crawl" else 0.78
        cmd_v = clamp(min(gspec["max_speed"] * 0.96, v_fric, v_turn, v_slope), min_v, gspec["max_speed"])
        if self.instability > 0.55:
            cmd_v = min(cmd_v, 0.34)
        return cmd_v, cmd_omega, gait, risk, true_min_mu

    def step(self) -> Dict[str, Any]:
        """Advance physics, perception, and safety controller by one DT (0.05s)."""
        if self.status != "running":
            return self.snapshot()

        # 1. Proprioceptive & odometry measurements (noisy for non-oracle policies)
        s_noise = self.dr.sensor_noise
        if self.policy == "oracle" or s_noise <= 0.0:
            obs_x, obs_y, obs_theta = self.x, self.y, self.theta
            obs_v, obs_slip, obs_instab = self.v, self.slip_ratio, self.instability
            cell_now = self.world.sample_cell(self.x, self.y)
            obs_slope = cell_now["slope_mag"]
        else:
            obs_x = self.x + self.rng.gauss(0.0, 0.16 * s_noise)
            obs_y = self.y + self.rng.gauss(0.0, 0.16 * s_noise)
            obs_theta = wrap_angle(self.theta + self.rng.gauss(0.0, 0.07 * s_noise))
            obs_v = max(0.0, self.v + self.rng.gauss(0.0, 0.15 * s_noise))
            obs_slip = clamp(self.slip_ratio + self.rng.gauss(0.0, 0.14 * s_noise), 0.0, 3.0)
            obs_instab = clamp(self.instability + self.rng.gauss(0.0, 0.09 * s_noise), 0.0, 1.2)
            cell_now = self.world.sample_cell(self.x, self.y)
            obs_slope = clamp(cell_now["slope_mag"] + self.rng.gauss(0.0, 0.06 * s_noise), 0.0, 0.7)

        # 2. Policy computes new command
        new_cmd_v, new_cmd_omega, new_gait, risk, est_mu = self._compute_control(
            obs_x, obs_y, obs_theta, obs_v, obs_slip, obs_instab, obs_slope
        )
        self.risk_score = risk
        self.est_mu = est_mu

        # 3. Apply FIFO actuation latency queue
        if self.delay_steps > 0:
            self.cmd_queue.append((new_cmd_v, new_cmd_omega, new_gait))
            cmd_v, cmd_omega, active_gait = self.cmd_queue.pop(0)
        else:
            cmd_v, cmd_omega, active_gait = new_cmd_v, new_cmd_omega, new_gait

        if self.manual_gait:
            active_gait = self.manual_gait
        self.gait = active_gait
        gspec = GAIT_SPECS[active_gait]
        self.gait_steps[active_gait] += 1

        # 4. True ground contact physics at (x, y)
        cell = self.world.sample_cell(self.x, self.y)
        mu_real = cell["real_mu"]
        drag = cell["drag"]
        roughness = cell["roughness"]
        compliance = cell["compliance"]
        sgx = cell["slope_gx"]
        sgy = cell["slope_gy"]
        slope_mag = min(0.65, cell["slope_mag"])
        cos_slope = math.sqrt(max(0.5, 1.0 - slope_mag * slope_mag))

        m_ratio = clamp(self.dr.mass_scale, 0.65, 1.75)
        sqrt_m = math.sqrt(m_ratio)

        fx, fy = math.cos(self.theta), math.sin(self.theta)
        lx, ly = -fy, fx

        # Gravity projections in robot body frame
        g_fwd = -GRAVITY * (sgx * fx + sgy * fy)
        g_lat = -GRAVITY * (sgx * lx + sgy * ly)

        # Yaw tracking
        yaw_tau = 0.13 * m_ratio
        self.omega += clamp((cmd_omega - self.omega) / yaw_tau, -6.5, 6.5) * DT

        # Whole-body leg feedforward: tracks cmd_v while overcoming drag & slope up to friction cap
        drag_resist = (
            drag * (1.0 + 0.75 * compliance * m_ratio) * (0.40 + 0.60 * abs(self.v)) * 2.1
        )
        accel_lim = gspec["accel_limit"] / sqrt_m
        a_des = clamp((cmd_v - self.v) / (0.18 * sqrt_m), -accel_lim * 1.45, accel_lim)
        # Motor climb/drag power cap on heavy loads
        a_des = min(a_des, max(0.25, accel_lim + 0.35 * g_fwd - 0.28 * drag_resist))

        # Required tangential foot traction (acceleration + centripetal + slope + stride touchdown shear)
        f_fwd = a_des - g_fwd + (drag_resist if self.v >= 0.0 else -drag_resist)
        f_lat = self.v * self.omega - g_lat
        a_steady = math.hypot(f_fwd, f_lat) * (0.62 + 0.38 * gspec["impact_factor"])
        a_dyn_shear = (
            (0.36 * abs(self.v) + 0.58 * roughness * abs(self.v))
            * (gspec["impact_factor"] ** 2)
            * (0.85 + 0.15 * m_ratio)
        )
        a_tan_demand = a_steady + a_dyn_shear

        # Coulomb friction envelope
        a_fric_max = mu_real * GRAVITY * cos_slope
        excess = max(0.0, a_tan_demand - a_fric_max)
        self.slip_ratio = clamp(excess / (GRAVITY * 0.28), 0.0, 2.8)

        # Apply achievable acceleration & lateral slip velocity
        if a_tan_demand > 1e-6 and excess > 0.0:
            fric_scale = a_fric_max / a_tan_demand
            a_fwd_actual = (a_des - g_fwd) * fric_scale + g_fwd - drag_resist * 0.35
            # Lateral slide when centripetal or cross-slope exceeds grip
            lat_uncomp = (g_lat - self.v * self.omega) * (1.0 - fric_scale)
            washout = self.rng.gauss(0.0, 0.58 * self.slip_ratio)
            self.v_lat = clamp(self.v_lat + (lat_uncomp + washout) * DT, -2.2, 2.2)
        else:
            a_fwd_actual = a_des
            # Lateral grip rapidly damps residual side-slip
            self.v_lat *= math.exp(-DT * (4.5 + 5.5 * mu_real))

        self.v = clamp(self.v + a_fwd_actual * DT, -0.35, gspec["max_speed"] * 1.15)

        # 5. Attitude / ZMP Instability Dynamics
        stab_m = gspec["stability_margin"]
        d_slip = self.slip_ratio * (1.55 / stab_m) * (0.72 + 0.38 * m_ratio)
        d_rough = (
            max(0.0, roughness + 0.80 * compliance * m_ratio - 0.08)
            * (self.v * self.v)
            * gspec["impact_factor"]
            / (2.45 * stab_m)
        )
        d_lat = abs(self.v_lat) * (0.60 + 0.78 * slope_mag) / stab_m
        d_lag = (
            0.28
            * (self.dr.latency_ms / 140.0)
            * abs(self.omega)
            * abs(self.v)
            / stab_m
        )
        d_bump = abs(self.rng.gauss(0.0, 0.09 * roughness * abs(self.v))) / stab_m
        d_up = d_slip + d_rough + d_lat + d_lag + d_bump

        # Active balance recovery (degraded on ice / under heavy payload / during slip)
        grip_rec = clamp(mu_real / 0.52, 0.14, 1.15)
        slip_penalty = 1.0 / (1.0 + 1.4 * self.slip_ratio)
        recovery = (
            gspec["recovery_rate"]
            * (0.28 + 0.72 * grip_rec)
            * slip_penalty
            / (m_ratio ** 0.58)
        )
        self.instability = clamp(
            self.instability + (d_up - recovery * (0.42 + 0.58 * self.instability)) * DT,
            0.0,
            1.25,
        )

        # 6. Integrate planar kinematics & gait phase
        dx = (self.v * fx + self.v_lat * lx) * DT
        dy = (self.v * fy + self.v_lat * ly) * DT
        self.x += dx
        self.y += dy
        self.theta = wrap_angle(self.theta + self.omega * DT)
        self.distance_m += math.hypot(dx, dy)
        self.gait_phase = (
            self.gait_phase
            + gspec["step_freq"]
            * (0.35 + 0.65 * clamp(abs(self.v) / gspec["max_speed"], 0.1, 1.25))
            * DT
        ) % 1.0

        # 7. Energy expenditure model (Joules)
        p_base = gspec["base_power"] * (0.50 + 0.50 * m_ratio)
        p_mech = (
            gspec["mech_cost"]
            * m_ratio
            * abs(self.v)
            * (1.0 + 1.8 * drag + 1.25 * compliance)
        )
        p_climb = max(0.0, -g_fwd) * (NOMINAL_MASS_KG * m_ratio) * max(0.0, self.v) * 2.1
        p_impact = 7.8 * gspec["impact_factor"] * (self.v * self.v) * m_ratio
        p_slip = 48.0 * self.slip_ratio * m_ratio
        self.energy_j += (p_base + p_mech + p_climb + p_impact + p_slip) * DT

        # 8. Update counters & check terminal conditions
        self.time += DT
        self.steps += 1
        self.sum_slip += self.slip_ratio
        self.sum_risk += self.risk_score
        if self.risk_score > self.peak_risk:
            self.peak_risk = self.risk_score
        if self.instability > self.peak_instability:
            self.peak_instability = self.instability

        dist_goal = math.hypot(self.world.goal[0] - self.x, self.world.goal[1] - self.y)
        if self.instability >= 1.0:
            self.status = "fell"
            self.fall_terrain = cell["terrain_name"]
        elif (
            self.x < 0.25
            or self.x > self.world.width - 0.25
            or self.y < 0.25
            or self.y > self.world.height - 0.25
        ):
            self.status = "out_of_bounds"
            self.fall_terrain = cell["terrain_name"]
        elif dist_goal <= 1.05:
            self.status = "success"
        elif self.time >= MAX_EPISODE_TIME:
            self.status = "timeout"

        snap = self.snapshot()
        if self.record_trace:
            self.trace.append(snap)
        return snap

    def snapshot(self) -> Dict[str, Any]:
        cell = self.world.sample_cell(self.x, self.y)
        return {
            "t": round(self.time, 3),
            "x": round(self.x, 3),
            "y": round(self.y, 3),
            "theta": round(self.theta, 4),
            "v": round(self.v, 3),
            "v_lat": round(self.v_lat, 3),
            "gait": self.gait,
            "gait_phase": round(self.gait_phase, 3),
            "risk": round(self.risk_score, 4),
            "instability": round(self.instability, 4),
            "slip": round(self.slip_ratio, 4),
            "true_mu": round(cell["real_mu"], 4),
            "est_mu": round(self.est_mu, 4),
            "true_terrain": cell["terrain_name"],
            "pred_terrain": TERRAIN_NAMES[self.last_perception["pred_id"]],
            "entropy": round(self.last_perception["entropy"], 4),
            "mu_residual": round(self.mu_residual_est, 4),
            "energy_j": round(self.energy_j, 2),
            "status": self.status,
        }

    def run(self) -> Dict[str, Any]:
        while self.status == "running":
            self.step()
        return self.summary()

    def summary(self) -> Dict[str, Any]:
        n = max(1, self.steps)
        gait_fracs = {
            g: round(self.gait_steps[g] / n, 4) for g in ("crawl", "trot", "bound")
        }
        perc_acc = (
            self.perception_correct / self.perception_total
            if self.perception_total > 0
            else 1.0
        )
        cot = self.energy_j / max(1.0, self.distance_m)
        return {
            "policy": self.policy,
            "status": self.status,
            "success": self.status == "success",
            "fell": self.status in ("fell", "out_of_bounds"),
            "timeout": self.status == "timeout",
            "fall_terrain": self.fall_terrain,
            "time_s": round(self.time, 3),
            "distance_m": round(self.distance_m, 3),
            "mean_speed_mps": round(self.distance_m / max(DT, self.time), 3),
            "energy_j": round(self.energy_j, 2),
            "cost_of_transport_j_per_m": round(cot, 2),
            "mean_risk": round(self.sum_risk / n, 4),
            "peak_risk": round(self.peak_risk, 4),
            "mean_slip": round(self.sum_slip / n, 4),
            "peak_instability": round(self.peak_instability, 4),
            "perception_accuracy": round(perc_acc, 4),
            "gait_fractions": gait_fracs,
            "confusion_matrix": self.confusion_counts,
        }


# ---------------------------------------------------------------------------
# Monte Carlo Batch Evaluation & Domain Gap Report Export
# ---------------------------------------------------------------------------


def _aggregate_policy_runs(
    policy: str, episodes: List[Dict[str, Any]]
) -> Dict[str, Any]:
    n = max(1, len(episodes))
    succ = [e for e in episodes if e["success"]]
    fell = [e for e in episodes if e["fell"]]
    timeout = [e for e in episodes if e["timeout"]]

    energies = [e["energy_j"] for e in episodes]
    succ_energies = [e["energy_j"] for e in succ]
    succ_times = [e["time_s"] for e in succ]
    cots = [e["cost_of_transport_j_per_m"] for e in episodes]
    slips = [e["mean_slip"] for e in episodes]
    risks = [e["mean_risk"] for e in episodes]
    accs = [e["perception_accuracy"] for e in episodes]

    fall_by_terrain: Dict[str, int] = {t: 0 for t in TERRAIN_NAMES}
    for e in fell:
        ft = e["fall_terrain"]
        if ft in fall_by_terrain:
            fall_by_terrain[ft] += 1

    gait_avg = {
        g: round(sum(e["gait_fractions"][g] for e in episodes) / n, 4)
        for g in ("crawl", "trot", "bound")
    }

    # Aggregate 6x6 semantic confusion matrix
    conf_sum = [[0] * 6 for _ in range(6)]
    for e in episodes:
        cm = e["confusion_matrix"]
        for i in range(6):
            for j in range(6):
                conf_sum[i][j] += cm[i][j]

    return {
        "policy": policy,
        "episodes": len(episodes),
        "success_count": len(succ),
        "fall_count": len(fell),
        "timeout_count": len(timeout),
        "success_rate": round(len(succ) / n, 4),
        "fall_rate": round(len(fell) / n, 4),
        "timeout_rate": round(len(timeout) / n, 4),
        "mean_energy_j": round(statistics.fmean(energies), 2),
        "std_energy_j": round(statistics.pstdev(energies), 2) if len(energies) > 1 else 0.0,
        "mean_success_energy_j": round(statistics.fmean(succ_energies), 2) if succ_energies else 0.0,
        "mean_success_time_s": round(statistics.fmean(succ_times), 2) if succ_times else 0.0,
        "mean_cost_of_transport_j_per_m": round(statistics.fmean(cots), 2),
        "mean_slip": round(statistics.fmean(slips), 4),
        "mean_risk": round(statistics.fmean(risks), 4),
        "mean_perception_accuracy": round(statistics.fmean(accs), 4),
        "gait_time_fractions": gait_avg,
        "falls_by_terrain": fall_by_terrain,
        "confusion_matrix": conf_sum,
    }


def evaluate_monte_carlo(
    master_seed: int = 2027,
    episodes: int = 200,
    dr: Optional[DomainRandomization] = None,
    preset: str = "mixed",
    policies: Sequence[str] = POLICIES,
    include_nominal_ref: bool = True,
    nominal_ref_episodes: int = 40,
) -> Dict[str, Any]:
    """Run paired Monte Carlo evaluation across policies using Common Random Numbers.

    Every policy traverses the exact same set of `episodes` deterministically
    generated randomized worlds, yielding low-variance paired comparisons and
    exact Sim2Real gap quantification.
    """
    if dr is None:
        dr = DomainRandomization()
    episodes = max(1, int(episodes))

    per_policy: Dict[str, List[Dict[str, Any]]] = {p: [] for p in policies}
    episode_samples: List[Dict[str, Any]] = []

    for ep in range(episodes):
        world_seed = derive_seed(master_seed, ep, 313)
        world = TerrainWorld(world_seed, dr, preset=preset)
        ep_row: Dict[str, Any] = {"episode": ep, "world_seed": world_seed}
        for p in policies:
            # Independent episode RNG stream per policy so perception jitter doesn't cross-couple
            ep_rng_seed = derive_seed(master_seed, ep, 500 + POLICIES.index(p))
            sim = QuadrupedSimulator(world, policy=p, episode_seed=ep_rng_seed)
            res = sim.run()
            per_policy[p].append(res)
            ep_row[p] = {
                "status": res["status"],
                "time_s": res["time_s"],
                "energy_j": res["energy_j"],
                "mean_slip": res["mean_slip"],
                "fall_terrain": res["fall_terrain"],
            }
        episode_samples.append(ep_row)

    policy_summaries = {
        p: _aggregate_policy_runs(p, per_policy[p]) for p in policies
    }

    # Optional Nominal Sim reference (measures true Sim -> Real drop for baseline)
    nominal_benchmark: Optional[Dict[str, Any]] = None
    if include_nominal_ref:
        nom_dr = DomainRandomization.nominal_sim()
        n_ref = min(episodes, max(10, int(nominal_ref_episodes)))
        nom_runs: Dict[str, List[Dict[str, Any]]] = {p: [] for p in policies}
        for ep in range(n_ref):
            w_seed = derive_seed(master_seed, ep, 313)
            w_nom = TerrainWorld(w_seed, nom_dr, preset=preset)
            for p in policies:
                ep_rng_seed = derive_seed(master_seed, ep, 900 + POLICIES.index(p))
                nom_runs[p].append(
                    QuadrupedSimulator(w_nom, policy=p, episode_seed=ep_rng_seed).run()
                )
        nominal_benchmark = {
            "episodes": n_ref,
            "domain_randomization": nom_dr.to_dict(),
            "policies": {
                p: {
                    "success_rate": _aggregate_policy_runs(p, nom_runs[p])["success_rate"],
                    "fall_rate": _aggregate_policy_runs(p, nom_runs[p])["fall_rate"],
                    "mean_energy_j": _aggregate_policy_runs(p, nom_runs[p])["mean_energy_j"],
                }
                for p in policies
            },
        }

    # Compute Sim2Real Gap & Gap Recovery metrics
    gap_metrics: Dict[str, Any] = {}
    if "baseline" in policy_summaries and "oracle" in policy_summaries:
        b_sr = policy_summaries["baseline"]["success_rate"]
        o_sr = policy_summaries["oracle"]["success_rate"]
        r_sr = policy_summaries.get("risk_aware", {}).get("success_rate", b_sr)
        oracle_gap = round(o_sr - b_sr, 4)
        risk_gain = round(r_sr - b_sr, 4)
        recovery_ratio = (
            round(risk_gain / oracle_gap, 4) if oracle_gap > 1e-6 else 1.0
        )
        gap_metrics["oracle_minus_baseline_success"] = oracle_gap
        gap_metrics["risk_aware_minus_baseline_success"] = risk_gain
        gap_metrics["gap_recovery_ratio"] = recovery_ratio
        gap_metrics["fall_rate_reduction"] = round(
            policy_summaries["baseline"]["fall_rate"]
            - policy_summaries.get("risk_aware", policy_summaries["baseline"])["fall_rate"],
            4,
        )
        if nominal_benchmark is not None:
            sim_b_sr = nominal_benchmark["policies"]["baseline"]["success_rate"]
            gap_metrics["baseline_sim_to_real_drop"] = round(sim_b_sr - b_sr, 4)
            sim_r_sr = nominal_benchmark["policies"].get("risk_aware", {}).get("success_rate", sim_b_sr)
            gap_metrics["risk_aware_sim_to_real_drop"] = round(sim_r_sr - r_sr, 4)

    return {
        "schema_version": SCHEMA_VERSION,
        "tool": "TerraTwin",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "config": {
            "seed": int(master_seed) & 0xFFFFFFFF,
            "episodes": episodes,
            "terrain_preset": preset,
            "world_meters": [WORLD_WIDTH, WORLD_HEIGHT],
            "grid_cells": [GRID_COLS, GRID_ROWS],
            "dt_s": DT,
            "max_episode_time_s": MAX_EPISODE_TIME,
        },
        "domain_randomization": dr.to_dict(),
        "sim2real_gap_metrics": gap_metrics,
        "nominal_sim_reference": nominal_benchmark,
        "policy_results": policy_summaries,
        "episode_samples": episode_samples,
    }


def export_report_json(report: Dict[str, Any], path: str) -> None:
    """Serialize a TerraTwin Domain Gap Report to pretty-printed JSON."""
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)


# ---------------------------------------------------------------------------
# Command-Line Interface
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="TerraTwin — Quadruped Sim2Real Gap Lab (Python CLI)"
    )
    parser.add_argument("--seed", type=int, default=2027, help="Master RNG seed")
    parser.add_argument("--episodes", type=int, default=200, help="Monte Carlo episodes")
    parser.add_argument(
        "--preset",
        choices=sorted(TERRAIN_PRESETS.keys()),
        default="mixed",
        help="Terrain distribution preset",
    )
    parser.add_argument("--friction-noise", type=float, default=0.28)
    parser.add_argument("--sensor-noise", type=float, default=0.24)
    parser.add_argument("--latency-ms", type=float, default=90.0)
    parser.add_argument("--mass-scale", type=float, default=1.18)
    parser.add_argument("--lighting", type=float, default=0.45)
    parser.add_argument("--export-json", type=str, default="", help="Output JSON report path")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    dr = DomainRandomization(
        friction_noise=args.friction_noise,
        sensor_noise=args.sensor_noise,
        latency_ms=args.latency_ms,
        mass_scale=args.mass_scale,
        lighting=args.lighting,
    )
    report = evaluate_monte_carlo(
        master_seed=args.seed,
        episodes=args.episodes,
        dr=dr,
        preset=args.preset,
    )
    print(f"TerraTwin Monte Carlo Evaluation | seed={args.seed} | episodes={args.episodes} | preset={args.preset}")
    print(f"Domain Randomization: {dr.to_dict()}")
    print("-" * 78)
    print(f"{'Policy':<14} {'Success%':>9} {'Fall%':>8} {'Timeout%':>9} {'Energy(J)':>10} {'Slip':>8} {'PercAcc%':>9}")
    for p in POLICIES:
        r = report["policy_results"][p]
        print(
            f"{p:<14} {r['success_rate']*100:>8.1f}% {r['fall_rate']*100:>7.1f}% "
            f"{r['timeout_rate']*100:>8.1f}% {r['mean_energy_j']:>10.1f} "
            f"{r['mean_slip']:>8.3f} {r['mean_perception_accuracy']*100:>8.1f}%"
        )
    print("-" * 78)
    gm = report["sim2real_gap_metrics"]
    print(
        f"Sim2Real Gap (Oracle - Baseline): {gm.get('oracle_minus_baseline_success', 0)*100:.1f} pp | "
        f"Risk-Aware Gain: +{gm.get('risk_aware_minus_baseline_success', 0)*100:.1f} pp | "
        f"Gap Recovery: {gm.get('gap_recovery_ratio', 0)*100:.1f}%"
    )
    if args.export_json:
        export_report_json(report, args.export_json)
        print(f"Exported Domain Gap JSON report -> {args.export_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
