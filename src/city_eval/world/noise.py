"""Pure-Python deterministic 2D value noise and fractal Brownian motion (fBm)."""

from __future__ import annotations

import math


def _hash_2d(ix: int, iy: int, seed: int) -> float:
    """Deterministic hash mapping (ix, iy, seed) -> [0.0, 1.0]."""
    n = (ix * 374761393) ^ (iy * 668265263) ^ (seed * 1442695041)
    n = (n ^ (n >> 13)) * 1274126177
    n = n ^ (n >> 16)
    return (n & 0x7FFFFFFF) / 0x7FFFFFFF


def _smoothstep(t: float) -> float:
    return t * t * (3.0 - 2.0 * t)


def value_noise_2d(x: float, y: float, seed: int) -> float:
    """Smoothly interpolated 2D value noise in [0.0, 1.0]."""
    x0 = math.floor(x)
    y0 = math.floor(y)
    tx = _smoothstep(x - x0)
    ty = _smoothstep(y - y0)

    v00 = _hash_2d(x0, y0, seed)
    v10 = _hash_2d(x0 + 1, y0, seed)
    v01 = _hash_2d(x0, y0 + 1, seed)
    v11 = _hash_2d(x0 + 1, y0 + 1, seed)

    vx0 = v00 + (v10 - v00) * tx
    vx1 = v01 + (v11 - v01) * tx
    return vx0 + (vx1 - vx0) * ty


def fbm_2d(
    x: float,
    y: float,
    seed: int,
    *,
    octaves: int = 4,
    lacunarity: float = 2.0,
    gain: float = 0.5,
) -> float:
    """Multi-octave fractal Brownian motion normalized to [0.0, 1.0]."""
    amplitude = 1.0
    frequency = 1.0
    total = 0.0
    norm = 0.0

    for octave in range(octaves):
        total += amplitude * value_noise_2d(x * frequency, y * frequency, seed + octave * 1013)
        norm += amplitude
        amplitude *= gain
        frequency *= lacunarity

    return total / norm if norm > 0.0 else 0.0
