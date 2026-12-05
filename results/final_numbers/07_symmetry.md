# Symmetry without a budget, official protocol (Tab. E1-E3, chairs row of Tab. A2)

Official protocol (`src/evaluation/eval.py`, input view 64, all 250 target views), one training seed per model, means without CI. Hidden = target cameras on the other side of the true mirror plane. Cars: Sym and control are 40,000-step fine-tunes of the released model (the 10,000-step row is the control's earlier checkpoint). Chairs: 10,000-step fine-tunes of the released chairs model.

## Cars (703 test cars, car 375 removed)

| model | plane | n_objects | PSNR_novel | SSIM_novel | LPIPS_novel | PSNR_hidden | LPIPS_hidden |
|---|---|---|---|---|---|---|---|
| Control, 10,000 steps | - | 703 | 23.91 | 0.9227 | 0.0766 | - | - |
| Control, 40,000 steps | - | 703 | 23.93 | 0.9230 | 0.0758 | 23.19 | 0.0858 |
| Sym | pred. | 703 | 24.21 | 0.9263 | 0.0711 | 23.64 | 0.0770 |
| Sym | true | 703 | 24.35 | 0.9282 | 0.0703 | 23.86 | 0.0758 |
| Sym, twins switched off | - | 703 | 23.78 | 0.9218 | 0.0770 | 22.96 | 0.0878 |
| Sym, colour shift off | true | 703 | 24.31 | 0.9277 | 0.0713 | 23.78 | 0.0777 |
| Sym, all switches forced on | true | 703 | 23.92 | 0.9247 | 0.0727 | 23.42 | 0.0765 |
| Sym, far side replaced by mirror (training-free) | true | 703 | 23.68 | 0.9261 | 0.0718 | 23.08 | 0.0733 |
| Sym, twin for every Gaussian (training-free) | true | 703 | 23.21 | 0.9182 | 0.0765 | 23.10 | 0.0770 |
| Sym + far-side keep gate | pred. | 703 | 24.21 | 0.9262 | 0.0711 | 23.64 | 0.0770 |
| Sym + far-side keep gate | true | 703 | 24.35 | 0.9282 | 0.0704 | 23.87 | 0.0759 |
| Pure mirroring | pred. | 703 | 23.87 | 0.9237 | 0.0745 | 23.45 | 0.0765 |
| Pure mirroring | true | 703 | 24.22 | 0.9278 | 0.0734 | 24.00 | 0.0748 |

## Chairs (1,317 test chairs)

| model | plane | n_objects | PSNR_novel | SSIM_novel | LPIPS_novel | PSNR_hidden | LPIPS_hidden |
|---|---|---|---|---|---|---|---|
| Released chairs model (Tab. A2) | - | 1317 | 24.43 | 0.9321 | 0.0675 | 24.01 | 0.0745 |
| Control, 10,000 steps | - | 1317 | 24.37 | 0.9321 | 0.0664 | 23.95 | 0.0733 |
| Sym, 10,000 steps | pred. | 1317 | 24.45 | 0.9323 | 0.0658 | 24.05 | 0.0722 |
| Sym, 10,000 steps | true | 1317 | 24.50 | 0.9330 | 0.0652 | 24.12 | 0.0714 |

## Plane CNN: angle between predicted and true plane normal (degrees)

| class | plane CNN | n_objects | angle_mean | angle_median |
|---|---|---|---|---|
| cars | plane2 (trained on cars) | 100 | 1.74 | 0.92 |
| chairs | plane_cc (trained on cars + chairs) | 100 | 4.35 | 1.51 |

**Sources:** `official/cars_control_10k_model_objects.txt`, `official/cars_control_40k_model.json`, `official/car375/cars_control_40k_model.json`, `official/cars_sym_model.json`, `official/car375/cars_sym_model.json`, `official/cars_sym_oracle.json`, `official/car375/cars_sym_oracle.json`, `official/cars_sym_twins_off.json`, `official/car375/cars_sym_twins_off.json`, `official/cars_sym_colour_off.json`, `official/car375/cars_sym_colour_off.json`, `official/cars_sym_oracle_on.json`, `official/car375/cars_sym_oracle_on.json`, `official/cars_sym_replace_far.json`, `official/car375/cars_sym_replace_far.json`, `official/cars_sym_twin_all.json`, `official/car375/cars_sym_twin_all.json`, `official/cars_sym_fargate_model.json`, `official/car375/cars_sym_fargate_model.json`, `official/cars_sym_fargate_oracle.json`, `official/car375/cars_sym_fargate_oracle.json`, `official/cars_sym_purem_model_n703.json`, `official/cars_sym_purem_oracle.json`, `official/car375/cars_sym_purem_oracle.json`, `official/chairs_released_model.json`, `official/chairs_control_10k_model.json`, `official/chairs_sym_10k_model.json`, `official/chairs_sym_10k_oracle.json`, `official/plane2_plane_scores.json`, `official/plane_cc_train.log`
