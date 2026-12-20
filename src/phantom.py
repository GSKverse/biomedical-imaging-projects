"""Modified Shepp-Logan head phantom plus a synthetic lesion, built from ellipses."""
import numpy as np

# (intensity, a, b, x0, y0, theta_deg) — Toft's modified Shepp-Logan
SHEPP_LOGAN = [
    (1.00, 0.69, 0.92, 0.00, 0.000, 0),
    (-0.80, 0.6624, 0.874, 0.00, -0.0184, 0),
    (-0.20, 0.11, 0.31, 0.22, 0.000, -18),
    (-0.20, 0.16, 0.41, -0.22, 0.000, 18),
    (0.10, 0.21, 0.25, 0.00, 0.350, 0),
    (0.10, 0.046, 0.046, 0.00, 0.100, 0),
    (0.10, 0.046, 0.046, 0.00, -0.100, 0),
    (0.10, 0.046, 0.023, -0.08, -0.605, 0),
    (0.10, 0.023, 0.023, 0.00, -0.606, 0),
    (0.10, 0.023, 0.046, 0.06, -0.605, 0),
]
# bright synthetic "lesion" that the segmentation step should find
LESION = (0.45, 0.10, 0.08, 0.35, -0.35, 25)


def _ellipse_mask(n, a, b, x0, y0, theta):
    y, x = np.mgrid[1:-1:n * 1j, -1:1:n * 1j]
    t = np.deg2rad(theta)
    xr = (x - x0) * np.cos(t) + (y - y0) * np.sin(t)
    yr = -(x - x0) * np.sin(t) + (y - y0) * np.cos(t)
    return (xr / a) ** 2 + (yr / b) ** 2 <= 1.0


def shepp_logan(n: int = 128, with_lesion: bool = True):
    """Return (image in [0, 1], ground-truth lesion mask)."""
    img = np.zeros((n, n), dtype=np.float64)
    for val, a, b, x0, y0, th in SHEPP_LOGAN:
        img[_ellipse_mask(n, a, b, x0, y0, th)] += val
    val, a, b, x0, y0, th = LESION
    lesion = _ellipse_mask(n, a, b, x0, y0, th)
    if with_lesion:
        img[lesion] += val
    img = np.clip(img, 0, None)
    return img / img.max(), lesion
