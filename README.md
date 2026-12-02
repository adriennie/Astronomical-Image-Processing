# Avoiding Output Collapse in Convolutional Denoising of Smart-Telescope Astronomical Images

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![TensorFlow 2.18](https://img.shields.io/badge/TensorFlow-2.18-FF6F00.svg?logo=TensorFlow&logoColor=white)](https://www.tensorflow.org/)

**Author:** Adrika Pradhan, Università della Svizzera italiana (USI), Lugano, Switzerland

Code, results and trained models for the paper. Every number below comes from
[`results/results.csv`](results/results.csv) and [`results/summary.json`](results/summary.json),
produced by one seeded run of [`denoising_experiments.ipynb`](denoising_experiments.ipynb).

![Noisy input, non-local means, Res-U-Net-16 and clean reference for one test image](paper/fig_teaser.png)

## At a glance

- **Task:** remove synthetic Gaussian noise (σ = 0.2) from 4,259 smart-telescope images from
  DeepSpaceYoloDataset, resized to 128 × 128.
- **Finding 1, collapse:** a plain convolutional autoencoder collapses to an **all-black output** for
  every input. Because 58 % of sky pixels are near-black, it still scores 21.96 dB PSNR, 5.3 dB
  *above* the noisy input. Only SSIM (0.098, below the noisy input's 0.108) reveals the failure.
- **Finding 2, recovery:** a residual U-Net (skip connections, noise-predicting output, batch
  normalisation, fresh noise in every batch) avoids the collapse and reaches **30.68 dB PSNR and
  0.710 SSIM**. That is 5.38 dB better than tuned non-local means, on 99.9 % of test images, and
  about 16× faster per image.
- **Lesson:** on dark-sky images, PSNR alone can rate a useless output well. Report SSIM too.

## Results

Test set: 852 images. Mean ± standard deviation over images.

| Method | PSNR (dB) | SSIM | ms / image | Parameters |
|---|---|---|---|---|
| Noisy input (no denoising) | 16.62 ± 0.23 | 0.108 ± 0.060 | – | – |
| Gaussian blur (σ = 2.0) | 22.72 ± 1.08 | 0.416 ± 0.106 | 0.37 | – |
| Median filter (5 × 5) | 24.86 ± 1.68 | 0.340 ± 0.044 | 1.05 | – |
| Non-local means (h = 40) | 25.30 ± 1.79 | 0.517 ± 0.136 | 55.19 | – |
| Plain CAE (collapses) | 21.96 ± 3.18 | 0.098 ± 0.156 | 2.38 | 49,731 |
| **Res-U-Net-16** | **30.68 ± 2.48** | **0.710 ± 0.078** | 3.46 | 119,267 |
| Res-U-Net-32 | 29.85 ± 2.18 | 0.652 ± 0.065 | 4.39 | 473,539 |

- Filter settings were tuned on 300 validation images only, never on the test set.
- Networks were timed on one NVIDIA Tesla T4 GPU (batch 64) and filters on the Kaggle CPU, so the
  times compare practical throughput, not identical hardware.

![Per-image PSNR and SSIM distributions](results/fig_psnr_ssim_hist.png)

## Method

**Data.** DeepSpaceYoloDataset images (Stellina and Vespera smart telescopes), resized to 128 × 128
with area interpolation and scaled to [0, 1]. Noisy inputs: `clip(clean + 0.2 · N(0, 1), 0, 1)`,
drawn once with a fixed seed. Split 80/20 (`random_state=42`); the last 10 % of the training part is
held out for validation, giving 3,066 / 341 / 852 train / validation / test images. The dataset's
YOLO annotations are not used.

**Plain CAE (baseline).** Two Conv(3 × 3) + ReLU + max-pool stages, a 32 × 32 × 32 bottleneck, a
mirrored upsampling decoder and a sigmoid output. MSE loss, Adam (lr 1e-3), batch 32, 20 epochs.

**Res-U-Net (improved).** Four changes to the CAE:
1. **Skip connections** (U-Net style) from each encoder level to the matching decoder level.
2. **Residual output:** a 1 × 1 convolution predicts the noise, and the output is
   `clip(noisy − predicted_noise, 0, 1)`.
3. **Batch normalisation:** two Conv–BN–ReLU layers per level, with widths b, 2b, 4b.
4. **Fresh noise every batch**, plus random flips and 90° rotations. Validation and test images keep
   the same fixed noise as every other method.

Training: Adam (lr 1e-3, halved on plateau), early stopping (patience 8, at most 60 epochs) with
best-weight restoration, mixed precision on the T4. Widths b = 16 and b = 32.

## Repository structure

```
.
├── denoising_experiments.ipynb   # the experiment notebook (produces every result)
├── paper/
│   ├── paper_v2.tex              # manuscript source (LaTeX, IEEEtran)
│   ├── references.bib
│   ├── IEEEtran.cls              # IEEE LaTeX class
│   └── fig_*.png                 # figures used in the paper
├── results/
│   ├── results.csv               # test-set summary table
│   ├── per_image_scores.csv      # PSNR and SSIM for every test image and method
│   ├── summary.json              # dataset sizes, tuned parameters, training details
│   ├── loss_history*.csv         # training curves
│   ├── test_files.csv            # which images form the test set
│   ├── fig_*.png                 # figures written by the notebook
│   └── *.keras                   # trained models (CAE, Res-U-Net-16, Res-U-Net-32)
├── LICENSE
└── README.md
```

## Reproducing the results

1. **Data:** download DeepSpaceYoloDataset from [Zenodo (record 8387071)](https://zenodo.org/records/8387071),
   or attach it as a dataset input on Kaggle.
2. **Run on Kaggle (recommended):** import `denoising_experiments.ipynb`, add the dataset as input,
   select **GPU T4 × 2** and click **Save & Run All**. A full run takes about 20 minutes.
3. **Run locally:** Python 3.10+, TensorFlow 2.18, OpenCV, scikit-image, scikit-learn, pandas,
   matplotlib. Change `image_dir` in the data cell to your local `images/` folder.

Seeds fix the noise, the split and the initialisation. GPU training is not bit-exact, so small
differences between runs are expected. In an earlier run, the two Res-U-Net widths swapped order
(by up to 0.8 dB), while the margin over non-local means stayed at about 5 dB.

## Limitations

- **Synthetic noise only:** clipped Gaussian noise at one level, not real telescope noise (Poisson
  shot noise, hot pixels, cosmic rays). The "clean" references are processed JPEGs, not noise-free
  ground truth.
- **Low resolution:** 128 × 128 removes much scientifically relevant fine structure.
- **No ablation:** the four Res-U-Net changes are evaluated together, so this work does not show
  which of them prevents the collapse.
- **One saved run:** variance across seeds is not measured.
- **No learned baselines:** DnCNN and U-Net are not retrained for comparison, and BM3D and wavelet
  denoising are not yet included.
- **No downstream task:** the effect on object detection is not measured.

## Citation

```bibtex
@misc{pradhan2026collapse,
  author = {Pradhan, Adrika},
  title  = {Avoiding Output Collapse in Convolutional Denoising of Smart-Telescope Astronomical Images},
  year   = {2026},
  note   = {Code: https://github.com/adriennie/Astronomical-Image-Processing}
}
```

When using the dataset, please also cite:
O. Parisot, "DeepSpaceYoloDataset: Annotated astronomical images captured with smart telescopes,"
*Data*, vol. 9, no. 1, p. 12, 2024. [doi:10.3390/data9010012](https://doi.org/10.3390/data9010012)

## Acknowledgments

This work began as a B.Tech project at the University of Petroleum and Energy Studies (UPES),
Dehradun, India. Thanks to the creators of DeepSpaceYoloDataset. An AI assistant (Claude, Anthropic)
was used to help restructure the experiment code and to draft and edit parts of the text. All
experiments were run by the author, who checked every result.

## License and contact

Released under the MIT License (see [LICENSE](LICENSE)). Questions: adrika.pradhan@usi.ch
