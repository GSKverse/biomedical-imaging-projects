"""Noise simulation and denoising filters."""
import numpy as np
from scipy import ndimage


def add_gaussian_noise(img, sigma, rng):
    """Additive white Gaussian noise (a simple model for low-dose / fast scans)."""
    return img + rng.normal(0.0, sigma, img.shape)


def add_rician_noise(img, sigma, rng):
    """Rician noise, the standard noise model for MRI magnitude images."""
    re = img + rng.normal(0.0, sigma, img.shape)
    im = rng.normal(0.0, sigma, img.shape)
    return np.sqrt(re ** 2 + im ** 2)


def gaussian_denoise(img, sigma=1.0):
    return ndimage.gaussian_filter(img, sigma)


def median_denoise(img, size=3):
    return ndimage.median_filter(img, size=size)


def normalize(img):
    lo, hi = np.percentile(img, [0.5, 99.5])
    return np.clip((img - lo) / (hi - lo + 1e-12), 0, 1)
