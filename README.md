# 3D Reconstruction From One Input Picture: 8.5× Less Storage, Almost the Same Quality

Taisia Kameneva, Paul Niggenaber — DL4CV project (Bocconi, 20600), built on
[Splatter Image](https://github.com/szymanowiczs/splatter-image) (Szymanowicz et al., CVPR 2024).

<img src="results/final_figures/fig_overview.png" alt="Overview of our model at test time: U-Net, budget mask, plane CNN, twin head, mirror step, rasterizer."/>

*Our model at test time (report Fig. 1). Dotted boxes mark our extensions; on the right a real Sym+FT10 output, 129° from the photo, with 10 % of the Gaussians kept.*

Splatter Image turns one 128×128 photo into 16,384 3D Gaussians (1.51 MB per object) in a single
U-Net pass. We add two levers to its quality-vs-storage trade-off:

1. **Budget mask** — keep only the top-k % Gaussians by a training-free *hybrid* rank (opacity + opacity × area)
   and fine-tune the network with this hard mask in the loop (FT-10: k = 10 %, AnyBudget: random k per step).
2. **Mirror-symmetry twins** — a frozen ResNet-18 predicts the object's mirror plane; every kept Gaussian on the
   camera's side gets a mirrored twin, whose visibility (switch) and colour shift come from a 1×1-conv head.
   Twins are rebuilt from the stored Gaussians (+4 numbers each, +17 % disk).

## Results

Main result (703 ShapeNet-SRN test cars, report Tab. 2):

| Model | Kept | MB / object | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|---|---|
| Splatter Image (released) | 100 % | 1.51 | 23.90 | 0.924 | 0.076 |
| Pruned, no training | 10 % | 0.15 | 21.25 | 0.896 | 0.106 |
| FT-10 | 10 % | 0.15 | 23.16 | 0.914 | 0.099 |
| **Sym+FT10** | 10 % | 0.18 | **23.43** | **0.918** | **0.090** |
| **Sym+AnyBudget** | 20 % | 0.35 | **23.79** | **0.923** | **0.078** |

<p align="center"><img src="results/final_figures/fig_tradeoff.png" width="560" alt="PSNR against disk per object."/></p>

PSNR against disk per object (report Fig. 3): budget fine-tuning lifts the curve where plain pruning collapses,
the twins lift it at every budget. Below, the hidden side about 130° from the input (report Fig. 4):

<img src="results/examples/hidden_side_comparison.png" alt="Hidden side of test cars for all models."/>

## Repository structure

```
datasets/          DATA     ShapeNet-SRN loader (srn.py), disk cache (cache_srn.py), zip extraction
scene/             MODEL    U-Net + twin head (gaussian_predictor.py), twins (symmetry.py), plane CNN
                            (plane_predictor.py), ranking rules + importance head + budget mask (importance.py)
src/training/      TRAIN    Splatter Image / symmetric model (train_network.py, Hydra configs in configs/),
                            budget fine-tuning (finetune_budget.py), importance head (train_head.py),
                            plane CNN (train_plane.py)
src/evaluation/    EVAL     official protocol, 250 views, with hidden-side scores (eval.py), our protocol for
                            rules x budgets (eval_budget.py), cost benchmark (benchmark_cost.py),
                            twin usage (sym_usage.py), tables and figures (make_all_tables.py, make_final_figures.py,
                            analyze_level1.py), qualitative figures and videos (vis_splatter.py, wild_splatter.py,
                            dump_views.py)
tests/                      unit tests of the symmetry code
results/                    raw scores, tables, figures, qualitative examples (see results/README.md)
```

Code added by us is marked: new files start with `# entirely new code file`; additions to the original
files (`src/evaluation/eval.py`, `src/training/train_network.py`, `scene/gaussian_predictor.py`, `datasets/`, `gaussian_renderer/`) are commented
or wrapped in `# ====` blocks.

## Setup

Linux with an NVIDIA GPU and the CUDA 12.1 toolkit for training and evaluation (steps 1–7), Python 3.8
(see the header of `requirements.txt` for the exact rasterizer commit):

```bash
conda create -n splatter-image python=3.8 -y && conda activate splatter-image
pip install torch==2.1.1 torchvision==0.16.1 --index-url https://download.pytorch.org/whl/cu121
git clone --recursive https://github.com/graphdeco-inria/gaussian-splatting.git
(cd gaussian-splatting && git checkout 54c035f7834b564019656c3e3fcc3646292f727d \
   && git submodule update --init --recursive && pip install --no-build-isolation submodules/diff-gaussian-rasterization)
pip install -r requirements.txt
```

**Data.** Download `srn_cars.zip` (and `srn_chairs.zip`) from the
[pixelNeRF data folder](https://drive.google.com/drive/folders/1PsT3uKwqHHD2bEEHkIXB99AlIjtmrEiR),
`export SHAPENET_DATASET_ROOT=/path/to/SRN` and `unzip srn_cars.zip -d $SHAPENET_DATASET_ROOT/srn_cars`
(the zip holds `cars_train/`, `cars_val/`, `cars_test/`, which must end up in `$SHAPENET_DATASET_ROOT/srn_cars/`). Optionally
`export SRN_CACHE_DIR=/path/to/cache` (one file per object, needed by `train_plane.py`; filled by
`python -m datasets.cache_srn`). The released Splatter Image checkpoints are downloaded automatically from Hugging Face.

## Pretrained models

Our trained models are on Hugging Face:
[Tkameneva/splatter-image-budget-sym](https://huggingface.co/Tkameneva/splatter-image-budget-sym)
(Sym+FT10, Sym+AnyBudget, FT-10, AnyBudget, Sym and the plane CNN, 1.1 GB). Download them into `weights/` at the
repository root (the symmetric models look for the plane CNN at `weights/plane2/`) and evaluate without training:

```bash
hf download Tkameneva/splatter-image-budget-sym --local-dir weights
python -m src.evaluation.eval_budget cars --experiment_path weights/sym_ft10 --ckpt model_best.pth \
    --criteria hybrid --budgets 0.1 --out results/test_sym_ft10
```

Folders: `sym_ft10/`, `sym_anybudget/`, `ft10/`, `anybudget/` (`model_best.pth`), `sym/` (`model_latest.pth`),
`plane2/plane_predictor.pth`. The twins are part of the `sym*` checkpoints (twin head) together with `plane2`.

## Reproducing the report

**Without a GPU, run only step 8.** It rebuilds every result table of the report (Tabs. 2, 3 and A2–G1) and the
plots (Fig. 3, B1, F1) from the stored scores in `results/raw/`. All other commands run from the repository root on one GPU; run directories go to `runs/` / `experiments_out/`
(not tracked). Every `eval_budget` evaluation writes `results/<out>_objects.csv` and `results/<out>_views.csv`; the `--out` names
below are the file names in `results/raw/`.

**1. Reproduction of Splatter Image (Tab. A2, A3)** — official protocol, released model:
```bash
python -m src.evaluation.eval cars     # 24.00 dB on 704 cars;  add --exclude_ids 876d92ce6a0e4bf399588eee976baae (blank car 375) for 703 cars
python -m src.evaluation.eval chairs
```

**2. Training-free ranking rules (Tab. B1–B4, Fig. B1)** — released model, our 25-view protocol:
```bash
python -m src.evaluation.eval_budget cars --criteria random opacity scale opacity_area hybrid edge_opacity \
    contribution contribution_bal contribution_iter contribution_iter_bal error_sens error_sens_signed merge \
    --out results/budget_full               # --start_idx / --max_objects split it over several GPUs
```

**3. Learned importance head (Tab. C1)**:
```bash
python -m src.training.train_head cars --steps 20000 --out runs/head_A             # ablations: --inputs rgb|gauss,
python -m src.training.train_head cars --out runs/abl_reference    # 8,000 steps, reference of the ablations, used in step 4
python -m src.evaluation.eval_budget cars --criteria learned --head_ckpt runs/head_A/head.pth \
    --budgets 0.1 0.05 0.01 --out results/test_head_A                               # --loss mse, --target error_sens
```

**4. Budget fine-tuning (Tab. D1, D2)** — from the released model:
```bash
python -m src.training.finetune_budget --mask none                --hours 10 --out runs/ft_ctrl       # control
python -m src.training.finetune_budget --mask hybrid --keep 0.10  --hours 10 --out runs/ft10_hybrid   # FT-10
python -m src.training.finetune_budget --mask hybrid --keep 0.05  --max_iters 6000  --out runs/ft5_hybrid
python -m src.training.finetune_budget --mask hybrid --keep_choices 0.05 0.1 0.2 1.0 --max_iters 12000 \
    --out runs/ft_anybudget                                                                           # AnyBudget
python -m src.training.finetune_budget --mask random --keep 0.10  --hours 10 --out runs/ft10_random   # Tab. D2
python -m src.training.finetune_budget --mask learned --keep 0.10 --head_ckpt runs/abl_reference/head.pth \
    --hours 10 --out runs/ft10_learned
# evaluation, e.g.
python -m src.evaluation.eval_budget cars --experiment_path runs/ft10_hybrid --ckpt model_best.pth \
    --criteria hybrid --budgets 1.0 0.2 0.1 0.05 --out results/test_ft10_hybrid
```

**5. Symmetry (Tab. E1–E4)** — plane CNN, then Sym and its control (40,000 steps from the released model):
```bash
mkdir -p runs/released_cars && cp "$(python -c "from huggingface_hub import hf_hub_download as d; print(d('szymanowiczs/splatter-image-v1', 'model_cars.pth'))")" runs/released_cars/model_latest.pth
python -m src.training.train_plane --out experiments_out/plane2 --steps 4000                 # cars
python -m src.training.train_plane --out experiments_out/plane_cc --categories cars chairs  # chairs
python -m src.training.train_network +dataset=cars +experiment=lpips_100k opt.pretrained_ckpt=runs/released_cars \
    opt.base_lr=2e-5 opt.iterations=40001 model.symmetry.enabled=true model.symmetry.near_side_only=true \
    model.symmetry.gt_plane_iters=0 \
    model.symmetry.plane_predictor=experiments_out/plane2/plane_predictor.pth hydra.run.dir=runs/sym_long
#   control: the same command with model.symmetry.enabled=false hydra.run.dir=runs/sym_control
python -m src.evaluation.eval cars --experiment_path runs/sym_long --sym_mode model    # also: oracle (true plane), twins_off, colour_off
#   step 8 reads these scores from results/raw/official/<run>_<mode>.json (eval.py --scores_path); the 704-car
#   runs also score car 375 alone (--only_ids, official/car375/), which step 8 removes for the 703-car means
python -m src.evaluation.sym_usage --model "Sym|runs/sym_long|model_latest.pth" --out results/sym_usage   # Tab. E4
```

**6. Symmetry + budget (Tab. 2, 3, F1–F4, Fig. 3, F1)** — budget fine-tuning that starts from Sym:
```bash
python -m src.training.finetune_budget --init_path runs/sym_long --mask hybrid --keep 0.10 --hours 10 --out runs/sym_ft10
python -m src.training.finetune_budget --init_path runs/sym_long --mask hybrid --keep_choices 0.05 0.1 0.2 1.0 \
    --max_iters 12000 --out runs/sym_anybudget
python -m src.evaluation.eval_budget cars --experiment_path runs/sym_anybudget --ckpt model_best.pth \
    --criteria hybrid --budgets 1.0 0.25 0.2 0.1 0.05 0.02 --out results/test_sym_anybudget
#   Tab. 3 / F2 test-time ablations of the same model: --sym_mode twins_off | oracle, --fp16,
#   --criteria opacity opacity_area random hybrid --budgets ... 0.5
```

**7. Cost (Tab. G1)** — on a full A100: `python -m src.evaluation.benchmark_cost --ft_path runs/ft10_hybrid --ft_ckpt model_best.pth --out results/cost`

**8. Tables and figures (laptop, no GPU, ~2 min, from `results/raw/`)**. This overwrites the committed files in
`results/final_numbers/` and `results/final_figures/`, so `git diff` shows any difference (the `.csv` files may
differ in the last float digits, and the figure files are rewritten, so compare them visually). To use your own runs, first copy `results/<out>_*.csv` into `results/raw/`
(plain `.csv` or `.csv.gz`):
```bash
conda create -n splatter-analysis python=3.10 -y && conda activate splatter-analysis
pip install -r requirements-analysis.txt
python -m src.evaluation.make_all_tables      # -> results/final_numbers/*.md, *.csv
python -m src.evaluation.make_final_figures   # -> results/final_figures/ (Fig. 3, B1, F1)
```

**9. Qualitative figures** (Fig. 4, F2, H1, A1, videos): `src/evaluation/vis_splatter.py`,
`wild_splatter.py` (internet photos) and `dump_views.py`; usage at the top of each file.

### Where each result of the report comes from

| Report | Code | Numbers |
|---|---|---|
| Tab. 1 | values from the Splatter Image paper | – |
| Tab. 2, F1, F3, F4, Fig. 3, F1 | `eval_budget.py`, `make_all_tables.py`, `make_final_figures.py` | `results/final_numbers/08_symmetry_x_budget.md`, `05_level3.md` |
| Tab. 3, D2, F2 | `eval_budget.py` (`--sym_mode`, `--fp16`, `--criteria`) | `10_ablations.md` |
| Tab. A1, A2, A3 | `eval.py`, `eval_budget.py` | `00_protocol.md`, `01_reproduction.md`, `02_viewpoint_full_model.md`; the 25-view row of A2 in `03_level1.csv` (`original`, `full`); paper rows of A2 cited from the Splatter Image paper |
| Tab. B1–B4, Fig. B1 | `importance.py`, `eval_budget.py`, `analyze_level1.py` | `03_level1.md` |
| Tab. C1 | `train_head.py` | `04_level2.md` |
| Tab. D1 | `finetune_budget.py` | `05_level3.md` |
| Tab. E1, E2, E3, A2 (chairs) | `train_network.py`, `eval.py`, `train_plane.py` | `07_symmetry.md` (from the `eval.py` and `train_plane.py` outputs in `results/raw/official/`) |
| Tab. E4 | `sym_usage.py` | `10_ablations.md` |
| Tab. G1 | `benchmark_cost.py` | `06_cost.md` |
| Fig. 4, F2, H1, A1 | `src/evaluation/` | `results/examples/` |

## Credits

Based on the official implementation of *Splatter Image: Ultra-Fast Single-View 3D Reconstruction*
(Szymanowicz, Rupprecht, Vedaldi, CVPR 2024), BSD-3 licence (see `LICENSE`). Datasets: ShapeNet-SRN (pixelNeRF release).

```
@inproceedings{szymanowicz24splatter,
  title={Splatter Image: Ultra-Fast Single-View 3D Reconstruction},
  author={Stanislaw Szymanowicz and Christian Rupprecht and Andrea Vedaldi},
  booktitle={CVPR}, year={2024}}
```
