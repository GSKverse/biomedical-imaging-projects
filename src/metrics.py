"""Image-quality and segmentation metrics."""
import numpy as np


def dice(pred, truth):
    """Dice similarity coefficient: 2|A∩B| / (|A|+|B|)."""
    pred, truth = pred.astype(bool), truth.astype(bool)
    denom = pred.sum() + truth.sum()
    return 1.0 if denom == 0 else 2.0 * np.logical_and(pred, truth).sum() / denom


def jaccard(pred, truth):
    pred, truth = pred.astype(bool), truth.astype(bool)
    union = np.logical_or(pred, truth).sum()
    return 1.0 if union == 0 else np.logical_and(pred, truth).sum() / union


def snr(img, roi, background):
    """Signal-to-noise ratio: mean(ROI) / std(background)."""
    return img[roi].mean() / (img[background].std() + 1e-12)


def cnr(img, roi_a, roi_b, background):
    """Contrast-to-noise ratio between two regions."""
    return abs(img[roi_a].mean() - img[roi_b].mean()) / (img[background].std() + 1e-12)


def psnr(clean, test):
    mse = np.mean((clean - test) ** 2)
    return 10 * np.log10(1.0 / mse) if mse > 0 else float("inf")
