# 3D Reconstruction From One Input Picture: 10× Less Storage, Almost the Same Quality

Taisia Kameneva, Paul Niggenaber — DL4CV project (Bocconi, 20600), built on
[Splatter Image](https://github.com/szymanowiczs/splatter-image) (Szymanowicz et al., CVPR 2024).

Splatter Image turns one 128×128 photo into 16,384 3D Gaussians (1.51 MB per object) in a single
U-Net pass. We add two levers to its quality-vs-storage trade-off:

1. **Budget mask** — keep only the top-k % Gaussians by a training-free *hybrid* rank (opacity + opacity × area)
   and fine-tune the network with this hard mask in the loop (FT-10: k = 10 %, AnyBudget: random k per step).
2. **Mirror-symmetry twins** — a frozen ResNet-18 predicts the object's mirror plane; every kept Gaussian on the
   camera's side gets a mirrored twin, whose visibility (switch) and colour shift come from a 1×1-conv head.
   Twins are rebuilt from the stored Gaussians (+4 numbers each, +17 % disk).

Main result (703 ShapeNet-SRN test cars, report Tab. 2):

| Model | Kept | MB / object | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|---|---|
| Splatter Image (released) | 100 % | 1.51 | 23.90 | 0.924 | 0.076 |
| Pruned, no training | 10 % | 0.15 | 21.25 | 0.896 | 0.106 |
| FT-10 | 10 % | 0.15 | 23.16 | 0.914 | 0.099 |
| **Sym+FT10** | 10 % | 0.18 | **23.43** | **0.918** | **0.090** |
| **Sym+AnyBudget** | 20 % | 0.35 | **23.79** | **0.923** | **0.078** |

## Repository structure

```
scene/                 model: gaussian_predictor.py (U-Net + twin head), symmetry.py (twins), plane_predictor.py (plane CNN)
datasets/              data loading (srn.py), SRN disk cache (cache_srn.py), zip extraction (extract_srn_zip.py)
train_network.py       training of Splatter Image and of the symmetric model (Hydra configs in configs/)
eval.py                official evaluation protocol (250 views), with hidden-side scores for the symmetric model
src/reduction/         budget part: ranking rules + importance head (importance.py), evaluation of rules x budgets
                       (eval_budget.py), importance-head training (train_head.py), budget fine-tuning
                       (finetune_budget.py), render-time / memory benchmark (benchmark_cost.py)
src/symmetry/          plane-CNN training (train_plane.py)
src/analysis/          tables and figures of the report from results/raw (make_all_tables.py, make_final_figures.py,
                       analyze_level1.py, sym_usage.py)
src/visualization/     qualitative figures and videos (vis_splatter.py, wild_splatter.py, dump_views.py, wild_objaverse.py)
tests/                 unit tests of the symmetry code (pytest)
results/               raw per-view scores, all tables, figures and qualitative examples (see results/README.md)
docs/                  detailed symmetry results (official protocol, chairs)
```

Code added by us is marked: new files start with `# entirely new code file from …`; additions to the original
files (`eval.py`, `train_network.py`, `scene/gaussian_predictor.py`, `datasets/`, `gaussian_renderer/`) are commented
or wrapped in `# ====` blocks.

## Setup

Python 3.10, CUDA 12.1 (see the header of `requirements.txt` for the exact rasterizer commit):

```bash
pip install torch==2.1.1 torchvision==0.16.1 --index-url https://download.pytorch.org/whl/cu121
git clone --recursive https://github.com/graphdeco-inria/gaussian-splatting.git
(cd gaussian-splatting && git checkout 54c035f7834b564019656c3e3fcc3646292f727d \
   && git submodule update --init --recursive && pip install submodules/diff-gaussian-rasterization)
pip install -r requirements.txt
```

**Data.** Download `srn_cars.zip` (and `srn_chairs.zip`) from the
[pixelNeRF data folder](https://drive.google.com/drive/folders/1PsT3uKwqHHD2bEEHkIXB99AlIjtmrEiR), unzip, and
`export SHAPENET_DATASET_ROOT=/path/to/SRN` (the folder that contains `srn_cars/`). Optionally
`export SRN_CACHE_DIR=/path/to/cache` (one file per object, needed by `train_plane.py`; filled by
`python -m datasets.cache_srn`). The released Splatter Image checkpoints are downloaded automatically from Hugging Face.

## Reproducing the report

All commands run from the repository root on one GPU; run directories go to `runs/` / `experiments_out/`
(not tracked). Every evaluation writes `results/<out>_objects.csv` and `results/<out>_views.csv`; the `--out` names
below are the file names in `results/raw/`.

**1. Reproduction of Splatter Image (Tab. A2, A3)** — official protocol, released model:
```bash
python eval.py cars            # 24.00 dB on 704 cars;  add --exclude_ids <car 375> for 703 cars
python eval.py chairs
```

**2. Training-free ranking rules (Tab. B1–B4, Fig. B1)** — released model, our 25-view protocol:
```bash
python -m src.reduction.eval_budget cars --criteria random opacity scale opacity_area hybrid edge_opacity \
    contribution contribution_bal contribution_iter contribution_iter_bal error_sens error_sens_signed merge \
    --out results/budget_full_part0          # use --start_idx / --max_objects to split over several GPUs
```

**3. Learned importance head (Tab. C1)**:
```bash
python -m src.reduction.train_head cars --steps 20000 --out runs/head_A             # ablations: --inputs rgb|gauss,
python -m src.reduction.eval_budget cars --criteria learned --head_ckpt runs/head_A/head.pth \
    --budgets 0.1 0.05 0.01 --out results/test_head_A                               # --loss mse, --target error_sens
```

**4. Budget fine-tuning (Tab. D1, D2, F1)** — from the released model:
```bash
python -m src.reduction.finetune_budget --mask none                --hours 10 --out runs/ft_ctrl       # control
python -m src.reduction.finetune_budget --mask hybrid --keep 0.10  --hours 10 --out runs/ft10_hybrid   # FT-10
python -m src.reduction.finetune_budget --mask hybrid --keep 0.05  --max_iters 6000  --out runs/ft5_hybrid
python -m src.reduction.finetune_budget --mask hybrid --keep_choices 0.05 0.1 0.2 1.0 --max_iters 12000 \
    --out runs/ft_anybudget                                                                           # AnyBudget
python -m src.reduction.finetune_budget --mask random --keep 0.10  --hours 10 --out runs/ft10_random   # Tab. D2
python -m src.reduction.finetune_budget --mask learned --keep 0.10 --head_ckpt runs/abl_reference/head.pth \
    --hours 10 --out runs/ft10_learned
# evaluation, e.g.
python -m src.reduction.eval_budget cars --experiment_path runs/ft10_hybrid --ckpt model_best.pth \
    --criteria hybrid --budgets 1.0 0.2 0.1 0.05 --out results/test_ft10_hybrid
```

**5. Symmetry (Tab. E1–E4)** — plane CNN, then Sym and its control (40,000 steps from the released model):
```bash
python -m src.symmetry.train_plane --out experiments_out/plane2 --steps 4000                 # cars
python -m src.symmetry.train_plane --out experiments_out/plane_cc --categories cars chairs  # chairs
python train_network.py +dataset=cars +experiment=lpips_100k opt.pretrained_ckpt=<released cars model dir> \
    opt.base_lr=2e-5 opt.iterations=40001 model.symmetry.enabled=true model.symmetry.near_side_only=true \
    model.symmetry.plane_predictor=experiments_out/plane2/plane_predictor.pth hydra.run.dir=runs/sym_long
#   control: the same command with model.symmetry.enabled=false
python eval.py cars --experiment_path runs/sym_long --sym_mode model    # also: oracle (true plane), twins_off, colour_off
python -m src.analysis.sym_usage --model "Sym|runs/sym_long|model_latest.pth" --out results/sym_usage   # Tab. E4
```

**6. Symmetry + budget (Tab. 2, 3, F1–F4, Fig. 3, F1)** — budget fine-tuning that starts from Sym:
```bash
python -m src.reduction.finetune_budget --init_path runs/sym_long --mask hybrid --keep 0.10 --hours 10 --out runs/sym_ft10
python -m src.reduction.finetune_budget --init_path runs/sym_long --mask hybrid --keep_choices 0.05 0.1 0.2 1.0 \
    --max_iters 12000 --out runs/sym_anybudget
python -m src.reduction.eval_budget cars --experiment_path runs/sym_anybudget --ckpt model_best.pth \
    --criteria hybrid --budgets 1.0 0.25 0.2 0.1 0.05 0.02 --out results/test_sym_anybudget
#   Tab. 3 / F3 test-time ablations of the same model: --sym_mode twins_off | oracle, --fp16,
#   --criteria opacity opacity_area random hybrid --budgets ... 0.5
```

**7. Cost (Tab. G1)** — on a full A100: `python -m src.reduction.benchmark_cost --ft_path runs/ft10_hybrid --ft_ckpt model_best.pth --out results/cost`

**8. Tables and figures (laptop, ~2 min, from `results/raw/`)**:
```bash
python -m src.analysis.make_all_tables      # -> results/final_numbers/*.md, *.csv
python -m src.analysis.make_final_figures   # -> results/final_figures/ (Fig. 3, B1, F1)
```

**9. Qualitative figures** (Fig. 4, F2, H1, A1, videos): `src/visualization/vis_splatter.py`,
`wild_splatter.py` (internet photos) and `dump_views.py`; usage at the top of each file.

### Where each result of the report comes from

| Report | Code | Numbers |
|---|---|---|
| Tab. 1 | values from the Splatter Image paper | – |
| Tab. 2, F1, F2, F4, Fig. 3, F1 | `eval_budget.py`, `make_all_tables.py`, `make_final_figures.py` | `results/final_numbers/08_symmetry_x_budget.md`, `05_level3.md` |
| Tab. 3, D2, F3 | `eval_budget.py` (`--sym_mode`, `--fp16`, `--criteria`) | `10_ablations.md` |
| Tab. A1, A2, A3 | `eval.py`, `eval_budget.py` | `00_protocol.md`, `01_reproduction.md`, `02_viewpoint_full_model.md` |
| Tab. B1–B4, Fig. B1 | `importance.py`, `eval_budget.py`, `analyze_level1.py` | `03_level1.md` |
| Tab. C1 | `train_head.py` | `04_level2.md` |
| Tab. D1 | `finetune_budget.py` | `05_level3.md` |
| Tab. E1, E2, E3 | `train_network.py`, `eval.py`, `train_plane.py` | `docs/symmetry-results.md` |
| Tab. E4 | `sym_usage.py` | `10_ablations.md` |
| Tab. G1 | `benchmark_cost.py` | `06_cost.md` |
| Fig. 4, F2, H1, A1 | `src/visualization/` | `results/examples/` |

## Credits

Based on the official implementation of *Splatter Image: Ultra-Fast Single-View 3D Reconstruction*
(Szymanowicz, Rupprecht, Vedaldi, CVPR 2024), BSD-3 licence (see `LICENSE`). Datasets: ShapeNet-SRN (pixelNeRF release).

```
@inproceedings{szymanowicz24splatter,
  title={Splatter Image: Ultra-Fast Single-View 3D Reconstruction},
  author={Stanislaw Szymanowicz and Christian Rupprecht and Andrea Vedaldi},
  booktitle={CVPR}, year={2024}}
```
