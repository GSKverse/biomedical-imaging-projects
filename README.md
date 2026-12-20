# 🧠 Biomedical Image Processing: Denoising & Lesion Segmentation

[![Imaging pipeline](https://github.com/GSKverse/biomedical-imaging-projects/actions/workflows/pipeline.yml/badge.svg)](https://github.com/GSKverse/biomedical-imaging-projects/actions/workflows/pipeline.yml)

**Python · NumPy · SciPy · medical image analysis** | part of [Sravan Kumar Gudipudi's portfolio](https://github.com/GSKverse)

A reproducible pipeline that simulates an MRI-style head scan, corrupts it with realistic
**Rician noise**, denoises it, segments a lesion automatically, and scores the result
against ground truth. A 600-run noise study then shows **how much preprocessing matters
for segmentation accuracy**.

> **Data note:** images are generated from the modified **Shepp-Logan phantom**, the standard
> test object in medical imaging research, plus a synthetic lesion. Ground truth is known
> exactly, so accuracy can be measured precisely. No patient data is used.

---

## 🔁 Pipeline

```mermaid
flowchart LR
    A[phantom.py<br/>Shepp-Logan + lesion] --> B[preprocess.py<br/>Rician noise model]
    B --> C{Denoise}
    C -->|Gaussian σ=1| D[normalize]
    C -->|Median 3×3| D
    C -->|none| D
    D --> E[segment.py<br/>2-level Otsu]
    E --> F[morphology<br/>open · label · close · fill]
    F --> G[metrics.py<br/>Dice · Jaccard · PSNR]
    G --> H[images/ + results/]
```

## 🔬 Segmentation logic

```mermaid
flowchart TD
    S[Denoised image] --> T1[Otsu pass 1 inside head mask<br/>fluid vs tissue]
    T1 --> T2[Otsu pass 2 on tissue pixels<br/>tissue vs bright structures]
    T2 --> O[Binary opening<br/>remove noise speckle]
    O --> L[Connected components]
    L --> K[Keep component ≥ 20 px<br/>with highest mean intensity]
    K --> R[Closing + hole filling → lesion mask]
```

Otsu's method is **implemented from scratch** in `segment.py` by maximizing the
between-class variance over the histogram, with no image library doing it.

---

## 🖼️ Worked example
![Pipeline example](images/pipeline_example.svg)

At noise σ = 0.14 the pipeline reaches **Dice = 0.975** (Jaccard 0.951) against the
ground-truth lesion.

## 📊 Noise robustness study
10 noise levels × 3 methods × 20 random trials = **600 runs** (`results/noise_study.csv`).

![Dice vs noise](images/dice_vs_noise.svg)

![PSNR vs noise](images/psnr_vs_noise.svg)

| Rician σ | No filter | Gaussian (σ=1) | Median (3×3) |
|---:|---:|---:|---:|
| 0.05 | 1.000 | 0.998 | 1.000 |
| 0.14 | 0.961 | 0.980 | 0.981 |
| 0.20 | 0.702 | 0.957 | 0.943 |
| 0.26 | 0.143 | 0.933 | 0.918 |
| 0.30 | 0.000 | 0.919 | 0.892 |

*Values are mean Dice.*

### Key findings
- **Without denoising, segmentation collapses above σ ≈ 0.17.** Noise pixels pass the
  threshold and break the lesion into speckle, so Dice falls from 0.96 to 0.
- **Both filters keep Dice above 0.89 even at σ = 0.30.** Gaussian smoothing is the most
  robust at high noise.
- **Better PSNR does not mean better segmentation.** At low noise, Gaussian smoothing has
  the *lowest* PSNR (20.7 dB vs 32.0 dB unfiltered) because it blurs edges, yet at high
  noise it gives the *best* Dice. Pick the filter for the downstream task, not just for
  image-quality metrics.

---

## 📐 Metrics implemented (`src/metrics.py`)
| Metric | Formula | Use |
|---|---|---|
| Dice | 2\|A∩B\| / (\|A\|+\|B\|) | segmentation overlap |
| Jaccard (IoU) | \|A∩B\| / \|A∪B\| | segmentation overlap |
| PSNR | 10·log₁₀(1/MSE) | image fidelity |
| SNR | mean(ROI) / std(background) | signal quality |
| CNR | \|μ_A − μ_B\| / σ_background | lesion conspicuity |

## ▶️ Run it
```bash
pip install -r requirements.txt
python run_pipeline.py        # ~3 s; writes images/ and results/
```

A GitHub Actions workflow (`.github/workflows/pipeline.yml`) reruns the full pipeline on
every code change and commits the regenerated figures and results, so everything shown
here always comes from the current code.

## 📁 Structure
```
├── run_pipeline.py      end-to-end experiment
├── src/
│   ├── phantom.py       Shepp-Logan phantom + lesion
│   ├── preprocess.py    Gaussian / Rician noise, filters, normalization
│   ├── segment.py       Otsu (from scratch) + morphology
│   ├── metrics.py       Dice, Jaccard, PSNR, SNR, CNR
│   └── svgchart.py      dependency-free SVG charts
├── images/              figures used in this README
├── results/             noise_study.csv
└── .github/workflows/   CI: rerun pipeline and commit outputs
```

## 🚀 Next steps
- Swap the phantom for real MRI slices from the public BraTS dataset
- Compare against a U-Net baseline (PyTorch / MONAI)
- Add non-local means and anisotropic diffusion filters

---

### 🔗 Project chain
⬅️ Previous: **[Data Analytics Portfolio](https://github.com/GSKverse/data-analytics-portfolio)** · 🏠 **[Profile](https://github.com/GSKverse)**
