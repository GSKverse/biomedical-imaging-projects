"""
End-to-end imaging pipeline:
phantom -> noise -> denoise -> segment -> evaluate, plus a noise-robustness study.

Run:  python run_pipeline.py
Writes figures to images/ and numbers to results/.
"""
import base64
import csv
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from metrics import dice, jaccard, psnr, snr                 # noqa: E402
from phantom import shepp_logan                              # noqa: E402
from preprocess import (add_rician_noise, gaussian_denoise,  # noqa: E402
                        median_denoise, normalize)
from segment import segment_brightest                        # noqa: E402
from svgchart import line_chart                              # noqa: E402

N = 128
SEED = 7
SIGMAS = [0.02, 0.05, 0.08, 0.11, 0.14, 0.17, 0.20, 0.23, 0.26, 0.30]
TRIALS = 20
METHODS = {
    "No filter": lambda x: x,
    "Gaussian (σ=1)": lambda x: gaussian_denoise(x, 1.0),
    "Median (3×3)": lambda x: median_denoise(x, 3),
}


def run_once(clean, truth, head, sigma, rng, method):
    noisy = add_rician_noise(clean, sigma, rng)
    den = normalize(METHODS[method](noisy))
    pred, _ = segment_brightest(den, foreground=head)
    return noisy, den, pred


def _to_rgb(img):
    g = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    return np.stack([g, g, g], axis=-1)


def _outline(mask):
    return mask & ~ndimage.binary_erosion(mask)


def panel_figure(path, clean, noisy, den, pred, truth, title_extra):
    panels = [_to_rgb(clean), _to_rgb(normalize(noisy)), _to_rgb(den)]
    ov = _to_rgb(den)
    ov[_outline(truth)] = (34, 197, 94)     # green = ground truth
    ov[_outline(pred)] = (239, 68, 68)      # red = prediction
    panels.append(ov)
    gap, w = 12, N
    canvas = Image.new("RGB", (4 * w + 3 * gap, w), "white")
    for i, p in enumerate(panels):
        canvas.paste(Image.fromarray(p), (i * (w + gap), 0))
    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=82)
    b64 = base64.b64encode(buf.getvalue()).decode()
    titles = ["1. Phantom", "2. Noisy (Rician)", "3. Denoised", "4. Segmentation"]
    W, H = canvas.width, w + 66
    svg = [f"<svg xmlns='http://www.w3.org/2000/svg' "
           f"xmlns:xlink='http://www.w3.org/1999/xlink' viewBox='0 0 {W} {H}' "
           f"width='{2*W}' height='{2*H}' "
           f"font-family='Segoe UI,Helvetica,Arial,sans-serif'>",
           f"<rect width='{W}' height='{H}' fill='white'/>"]
    for i, t in enumerate(titles):
        svg.append(f"<text x='{i*(w+gap)+w/2}' y='16' text-anchor='middle' "
                   f"font-size='10' font-weight='600' fill='#111827'>{t}</text>")
    svg.append(f"<image x='0' y='28' width='{W}' height='{w}' "
               f"href='data:image/jpeg;base64,{b64}' "
               f"xlink:href='data:image/jpeg;base64,{b64}'/>")
    svg.append(f"<text x='{W/2}' y='{H-26}' text-anchor='middle' font-size='9' "
               f"fill='#374151'>{title_extra}</text>")
    svg.append(f"<text x='{W/2}' y='{H-10}' text-anchor='middle' font-size='9'>"
               f"<tspan fill='#16a34a'>■ ground truth</tspan>   "
               f"<tspan fill='#dc2626'>■ predicted lesion</tspan></text>")
    svg.append("</svg>")
    Path(path).write_text("\n".join(svg))


def main():
    rng = np.random.default_rng(SEED)
    (ROOT / "images").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)

    clean, truth = shepp_logan(N)
    head = ndimage.binary_erosion(ndimage.binary_fill_holes(clean > 0.05), iterations=6)
    background = ~ndimage.binary_dilation(clean > 0.01, iterations=4)

    # ---- single worked example --------------------------------------------
    sigma = 0.14
    noisy, den, pred = run_once(clean, truth, head, sigma, rng, "Gaussian (σ=1)")
    d = dice(pred, truth)
    print(f"Example σ={sigma}: Dice={d:.3f}, Jaccard={jaccard(pred, truth):.3f}, "
          f"SNR noisy={snr(noisy, truth, background):.1f}")
    panel_figure(ROOT / "images/pipeline_example.svg", clean, noisy, den, pred,
                 truth, f"Rician noise σ = {sigma}  ·  Dice = {d:.3f}")

    # ---- noise robustness study -------------------------------------------
    rows, mean_dice, mean_psnr = [], {m: [] for m in METHODS}, {m: [] for m in METHODS}
    for s in SIGMAS:
        for m in METHODS:
            ds, ps = [], []
            for _ in range(TRIALS):
                noisy, den, pred = run_once(clean, truth, head, s, rng, m)
                ds.append(dice(pred, truth))
                ps.append(psnr(clean, np.clip(METHODS[m](noisy), 0, 1)))
            mean_dice[m].append(float(np.mean(ds)))
            mean_psnr[m].append(float(np.mean(ps)))
            rows.append([s, m, round(np.mean(ds), 4), round(np.std(ds), 4),
                         round(np.mean(ps), 2)])
    with open(ROOT / "results/noise_study.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["noise_sigma", "method", "dice_mean", "dice_std", "psnr_db"])
        w.writerows(rows)

    print("\nnoise_sigma | " + " | ".join(METHODS))
    for i, s in enumerate(SIGMAS):
        print(f"{s:>11} | " + " | ".join(f"{mean_dice[m][i]:.3f}" for m in METHODS))

    xl = [f"{s:.2f}" for s in SIGMAS]
    line_chart(ROOT / "images/dice_vs_noise.svg", xl, mean_dice,
               f"Segmentation Dice vs. Noise Level ({TRIALS} trials each)",
               ylabel="Mean Dice", xlabel="Rician noise σ")
    line_chart(ROOT / "images/psnr_vs_noise.svg", xl, mean_psnr,
               "Image Quality (PSNR) vs. Noise Level",
               ylabel="PSNR (dB)", xlabel="Rician noise σ")


if __name__ == "__main__":
    main()
