"""Threshold-based lesion segmentation (Otsu + connected components)."""
import numpy as np
from scipy import ndimage


def otsu_threshold(img, bins=256):
    """Otsu's method implemented from scratch: maximise between-class variance."""
    hist, edges = np.histogram(img.ravel(), bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers) / np.maximum(w0, 1)
    m1 = (np.sum(hist * centers) - np.cumsum(hist * centers)) / np.maximum(w1, 1)
    between = w0 * w1 * (m0 - m1) ** 2
    return centers[np.argmax(between)]


def segment_brightest(img, foreground=None, min_size=20):
    """
    Segment the brightest compact structure (e.g. an enhancing lesion):
      1. Otsu inside the foreground separates dark fluid from tissue.
      2. A second Otsu on the tissue pixels separates bright structures.
      3. Morphological opening removes noise speckle.
      4. Among components of at least `min_size` pixels, keep the one with
         the highest mean intensity, then close and fill holes.
    """
    if foreground is None:
        foreground = img > otsu_threshold(img)
    t1 = otsu_threshold(img[foreground])
    tissue = foreground & (img > t1)
    t2 = otsu_threshold(img[tissue])
    mask = ndimage.binary_opening((img > t2) & foreground, iterations=1)
    labels, n = ndimage.label(mask)
    if n == 0:
        return mask, t2
    idx = np.arange(1, n + 1)
    sizes = ndimage.sum(mask, labels, idx)
    means = ndimage.mean(img, labels, idx)
    means[sizes < min_size] = -np.inf
    if np.all(np.isinf(means)):
        return np.zeros_like(mask), t2
    mask = labels == idx[np.argmax(means)]
    mask = ndimage.binary_closing(mask, iterations=1)
    return ndimage.binary_fill_holes(mask), t2
