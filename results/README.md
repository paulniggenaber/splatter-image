# Results

| Folder | Contents |
|---|---|
| `raw/` | raw evaluation outputs (`*_objects.csv`, `*_views.csv.gz`): one row per test object or per object and view, and `official/` with the `eval.py` scores (official protocol) of the symmetry and chairs runs and the plane-angle logs; every result table and plot is computed from these |
| `final_numbers/` | all result tables (`.md` and `.csv`, each with its sources) |
| `final_figures/` | the plots of the report (Fig. 3, B1, F1, built by `make_final_figures`) and the model diagram (Fig. 1, `fig_overview.png`, drawn by hand) |
| `examples/` | qualitative examples: hidden-side comparison, internet photos, 360-degree videos |

Rebuild all result tables and plots from `raw/` (a laptop is enough, about two minutes; environment as in step 8 of the main README):

```bash
python -m src.evaluation.make_all_tables
python -m src.evaluation.make_final_figures
```

`raw/` is produced on a GPU by `python -m src.evaluation.eval_budget` (and `src.evaluation.sym_usage`), `raw/official/`
by `src.evaluation.eval` and `src.training.train_plane`;
the `--out` name of each run is the file prefix, e.g. `test_sym_anybudget`.
