# MACE models on 3B-69: three-body errors

Made by `analysis/compare_models_3b69.py` at commit `6e2f5ab` (tracked files edited: False).
All values in kcal/mol. Error = model minus reference.

95% ranges: the 22 non-water kinds are resampled whole, 10,000 times, seed 0,
as in `analysis/main_graph.py`. Every model uses the same resamples. The water
column has no range, because it is one kind with 3 trimers.

## Table 1: error of each model

| Model | RMSE, 66 non-water | 95% range | RMSE, 3 water | Average signed error, 66 |
|---|---|---|---|---|
| MACE-OFF23 small | 0.435 | 0.346 to 0.519 | 0.041 | -0.001 |
| MACE-OFF23 medium | 0.299 | 0.219 to 0.388 | 0.171 | -0.016 |
| MACE-OFF23 large | 0.320 | 0.236 to 0.400 | 0.137 | -0.096 |
| MACE-OFF24 medium | 0.246 | 0.179 to 0.312 | 0.137 | +0.035 |
| MACE-POLAR-1 medium | 0.161 | 0.125 to 0.195 | 0.078 | -0.104 |
| Guessing zero | 0.598 | 0.432 to 0.751 | 1.726 | +0.072 |

## Table 2: difference from MACE-OFF23 medium

Negative means a lower RMSE than MACE-OFF23 medium.

| Model | RMSE minus MACE-OFF23 medium, 66 non-water | 95% range of difference |
|---|---|---|
| MACE-OFF23 small | +0.136 | +0.053 to +0.222 |
| MACE-OFF23 large | +0.021 | -0.026 to +0.076 |
| MACE-OFF24 medium | -0.053 | -0.109 to +0.015 |
| MACE-POLAR-1 medium | -0.138 | -0.240 to -0.047 |
| Guessing zero | +0.299 | +0.159 to +0.425 |
