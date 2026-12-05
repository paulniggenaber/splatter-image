# Symmetry without a budget (official protocol)

Numbers behind report Tab. E1, E2, E3 and the chairs rows of Tab. A2. Official protocol (`src/evaluation/eval.py`,
input view 64, all 250 target views), one training seed per model, means without CI. **Written by hand**: the per-object
score files of these runs are not in `results/raw/`, so `make_all_tables` does not rebuild this file.
"Hidden side" = target cameras on the other side of the true mirror plane than the input camera.

## Cars (703 test cars, car 375 left out because all its images are blank)

Sym and control: 40,000-step fine-tune of the released cars model, lr 2e-5, LPIPS loss; only the twins differ
(training command in `README.md`, step 5). Test-time rows: `eval.py --sym_mode <mode>`.

| Model / change | Plane | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Hidden PSNR ↑ | Hidden LPIPS ↓ |
|---|---|---|---|---|---|---|
| Released model (704-car run, car 375 subtracted) | – | 23.93 | 0.923 | 0.077 | – | – |
| Control, 10,000 steps | – | 23.91 | – | – | – | – |
| Control, 40,000 steps | – | 23.93 | 0.9230 | 0.0758 | 23.19 | 0.0858 |
| **Sym** (`model`) | pred. | **24.21** | **0.9263** | **0.0711** | **23.64** | 0.0770 |
| Sym (`oracle`) | true | 24.35 | 0.9282 | 0.0703 | 23.86 | 0.0758 |
| Sym, twins switched off (`twins_off`) | – | 23.78 | 0.9218 | 0.0770 | 22.96 | 0.0878 |
| Sym, colour shift off (`colour_off`) | true | 24.31 | 0.9277 | 0.0713 | 23.78 | 0.0777 |
| Sym, all switches forced on (`oracle_on`) | true | 23.92 | 0.9247 | 0.0727 | 23.42 | 0.0765 |
| Sym, far side replaced by mirror (`replace_far`, training-free) | true | 23.68 | 0.9261 | 0.0718 | 23.08 | 0.0733 |
| Sym, twin for every Gaussian (`twin_all`, training-free) | true | 23.21 | 0.9182 | 0.0765 | 23.10 | 0.0770 |
| Sym + far-side keep gate (`model.symmetry.far_gate=true`) | pred. | 24.21 | 0.9262 | 0.0711 | 23.64 | 0.0770 |
| Sym + far-side keep gate | true | 24.35 | 0.9282 | 0.0704 | 23.87 | 0.0759 |
| Pure mirroring (`model.symmetry.replace_far=true`) | pred. | 23.87 | 0.9237 | 0.0745 | 23.45 | 0.0765 |
| Pure mirroring | true | 24.22 | 0.9278 | 0.0734 | 24.00 | 0.0748 |

Sym vs. control: +0.28 dB PSNR overall, +0.45 dB on the hidden side. The learned switch keeps about 80 % of the twins off.

## Chairs (all 1,317 test chairs)

Sym and control: 10,000-step fine-tune of the released chairs model on all 4,612 training chairs, lr 2e-5,
plane CNN `plane_cc` (trained on cars + chairs).

| Model | Plane | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Hidden PSNR ↑ | Hidden LPIPS ↓ |
|---|---|---|---|---|---|---|
| Released chairs model (Tab. A2) | – | 24.43 | 0.9321 | 0.0675 | 24.01 | 0.0745 |
| Control, 10,000 steps | – | 24.37 | 0.9321 | 0.0664 | 23.95 | 0.0733 |
| Sym, 10,000 steps | pred. | 24.45 | 0.9323 | 0.0658 | 24.05 | 0.0722 |
| Sym, 10,000 steps | true | 24.50 | 0.9330 | 0.0652 | 24.12 | 0.0714 |

Sym vs. control: +0.08 dB, below the 0.1 dB noise line, so no gain is claimed.

## Plane CNN: angle between predicted and true mirror plane (`src/training/train_plane.py`, test images)

| Class | Plane CNN | Mean | Median |
|---|---|---|---|
| Cars | `plane2` (trained on cars) | 1.5–1.7° (only the range was recorded) | about 1° |
| Chairs | `plane_cc` (trained on cars + chairs) | 4.4° | 1.5° |
