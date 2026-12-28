# Small first network (control) on unseen kinds

Output of `python -m analysis.control_graph` at commit `cff329e`, run once on 2026-12-28.
All values in kcal/mol. The prediction and the rules were committed in `320392b`, before
any test error of the small network was calculated.

| At 16 new kinds | Difference in RMSE | 95% range | By the rule |
|---|---|---|---|
| Small minus the first network (size) | +0.063 | +0.031 to +0.099 | Small is worse |
| SHIFT minus small (design, same size) | -0.052 | -0.111 to +0.002 | No difference claimed |
| Small minus MACE | +0.051 | -0.000 to +0.117 | No difference claimed |

"By the rule" means: a difference is claimed only if the whole 95% range is on one side of
zero. The prediction was an RMSE above 0.299 with 16 new kinds. The result is 0.350.

```
MACE-OFF23 medium 0.299   MACE-POLAR-1 0.161   physics (AIFF) 0.099

RMSE on unseen kinds, with training error on seen kinds in brackets
kinds          first network   small first network                 SHIFT   SHIFT without extra
    0           0.384 (none)          0.410 (none)          0.407 (none)          0.427 (none)
    2          0.328 (0.000)         0.379 (0.000)         0.371 (0.000)         0.411 (0.000)
    4          0.321 (0.000)         0.360 (0.000)         0.356 (0.000)         0.399 (0.000)
    8          0.323 (0.000)         0.378 (0.000)         0.332 (0.000)         0.456 (0.000)
   16          0.287 (0.000)         0.350 (0.000)         0.297 (0.000)         0.443 (0.000)

RMSE of small first network minus MACE
 0 kinds   +0.111   +0.044 to +0.187    6 of 22 kinds improved   worse
 2 kinds   +0.080   +0.030 to +0.132    4 of 22 kinds improved   worse
 4 kinds   +0.060   +0.018 to +0.107    7 of 22 kinds improved   worse
 8 kinds   +0.079   +0.026 to +0.143    7 of 22 kinds improved   worse
16 kinds   +0.051   -0.000 to +0.117    5 of 22 kinds improved   not clear

RMSE of small first network minus first network
 0 kinds   +0.026   -0.014 to +0.073    7 of 22 kinds improved   not clear
 2 kinds   +0.051   +0.017 to +0.092    4 of 22 kinds improved   worse
 4 kinds   +0.039   +0.010 to +0.063    5 of 22 kinds improved   worse
 8 kinds   +0.056   +0.029 to +0.082    6 of 22 kinds improved   worse
16 kinds   +0.063   +0.031 to +0.099    5 of 22 kinds improved   worse

RMSE of SHIFT minus small first network
 0 kinds   -0.004   -0.043 to +0.039   12 of 22 kinds improved   not clear
 2 kinds   -0.008   -0.043 to +0.026   14 of 22 kinds improved   not clear
 4 kinds   -0.004   -0.044 to +0.038   10 of 22 kinds improved   not clear
 8 kinds   -0.046   -0.083 to -0.014   16 of 22 kinds improved   better
16 kinds   -0.052   -0.111 to +0.002   15 of 22 kinds improved   not clear

RMSE of SHIFT minus MACE
 0 kinds   +0.108   +0.033 to +0.191    5 of 22 kinds improved   worse
 2 kinds   +0.072   +0.015 to +0.134    6 of 22 kinds improved   worse
 4 kinds   +0.057   -0.001 to +0.126    6 of 22 kinds improved   not clear
 8 kinds   +0.033   -0.028 to +0.102    8 of 22 kinds improved   not clear
16 kinds   -0.002   -0.045 to +0.048    9 of 22 kinds improved   not clear

RMSE of SHIFT minus first network
 0 kinds   +0.023   -0.027 to +0.086   11 of 22 kinds improved   not clear
 2 kinds   +0.043   +0.011 to +0.079    8 of 22 kinds improved   worse
 4 kinds   +0.035   +0.002 to +0.068   10 of 22 kinds improved   worse
 8 kinds   +0.010   -0.041 to +0.050   11 of 22 kinds improved   not clear
16 kinds   +0.011   -0.033 to +0.052   11 of 22 kinds improved   not clear

RMSE of SHIFT without extra minus MACE
 0 kinds   +0.128   +0.059 to +0.210    3 of 22 kinds improved   worse
 2 kinds   +0.112   +0.044 to +0.197    7 of 22 kinds improved   worse
 4 kinds   +0.100   +0.024 to +0.210    7 of 22 kinds improved   worse
 8 kinds   +0.157   +0.063 to +0.299    1 of 22 kinds improved   worse
16 kinds   +0.144   +0.068 to +0.232    5 of 22 kinds improved   worse

RMSE of SHIFT without extra minus first network
 0 kinds   +0.044   -0.044 to +0.142    8 of 22 kinds improved   not clear
 2 kinds   +0.083   +0.021 to +0.164   10 of 22 kinds improved   worse
 4 kinds   +0.079   +0.001 to +0.174    6 of 22 kinds improved   worse
 8 kinds   +0.134   +0.038 to +0.252    4 of 22 kinds improved   worse
16 kinds   +0.156   +0.087 to +0.225    4 of 22 kinds improved   worse

saved figures/control_graph.png
```

- The last two ranges only just include zero. Unrounded, they end at +0.0021 and start at
  -0.0001. With 200,000 resamples and another seed they end at +0.0020 and start at -0.0007.
- The small network was trained at learning rate 0.001 and the first network at 0.0003, so
  "small minus the first network" compares two tuned networks, not size alone.
- SHIFT's inputs and scaling both differ from the small network's, so "SHIFT minus small"
  cannot separate those two.
- Each repeat has its own seed and its own split, so the ranges do not show how much the
  seed alone matters.
