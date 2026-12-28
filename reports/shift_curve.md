# SHIFT on unseen kinds of molecules

Output of `python -m analysis.shift_graph` at commit `2fe8ce0`, run once on 2026-12-28.
All values in kcal/mol. The prediction and the rule for a win were committed in
`d88996f`, before any SHIFT test error was calculated.

```
MACE-OFF23 medium 0.299   MACE-POLAR-1 0.161   physics (AIFF) 0.099

RMSE on unseen kinds, with training error on seen kinds in brackets
kinds          first network                 SHIFT   SHIFT without extra
    0           0.384 (none)          0.407 (none)          0.427 (none)
    2          0.328 (0.000)         0.371 (0.000)         0.411 (0.000)
    4          0.321 (0.000)         0.356 (0.000)         0.399 (0.000)
    8          0.323 (0.000)         0.332 (0.000)         0.456 (0.000)
   16          0.287 (0.000)         0.297 (0.000)         0.443 (0.000)

RMSE minus MACE's
SHIFT                 0 kinds   +0.108   +0.033 to +0.191    5 of 22 kinds improved   worse
SHIFT                 2 kinds   +0.072   +0.015 to +0.134    6 of 22 kinds improved   worse
SHIFT                 4 kinds   +0.057   -0.001 to +0.126    6 of 22 kinds improved   not clear
SHIFT                 8 kinds   +0.033   -0.028 to +0.102    8 of 22 kinds improved   not clear
SHIFT                16 kinds   -0.002   -0.045 to +0.048    9 of 22 kinds improved   not clear
SHIFT without extra   0 kinds   +0.128   +0.059 to +0.210    3 of 22 kinds improved   worse
SHIFT without extra   2 kinds   +0.112   +0.044 to +0.197    7 of 22 kinds improved   worse
SHIFT without extra   4 kinds   +0.100   +0.024 to +0.210    7 of 22 kinds improved   worse
SHIFT without extra   8 kinds   +0.157   +0.063 to +0.299    1 of 22 kinds improved   worse
SHIFT without extra  16 kinds   +0.144   +0.068 to +0.232    5 of 22 kinds improved   worse

RMSE minus the first network's
SHIFT                 0 kinds   +0.023   -0.027 to +0.086   11 of 22 kinds improved   not clear
SHIFT                 2 kinds   +0.043   +0.011 to +0.079    8 of 22 kinds improved   worse
SHIFT                 4 kinds   +0.035   +0.002 to +0.068   10 of 22 kinds improved   worse
SHIFT                 8 kinds   +0.010   -0.041 to +0.050   11 of 22 kinds improved   not clear
SHIFT                16 kinds   +0.011   -0.033 to +0.052   11 of 22 kinds improved   not clear
SHIFT without extra   0 kinds   +0.044   -0.044 to +0.142    8 of 22 kinds improved   not clear
SHIFT without extra   2 kinds   +0.083   +0.021 to +0.164   10 of 22 kinds improved   worse
SHIFT without extra   4 kinds   +0.079   +0.001 to +0.174    6 of 22 kinds improved   worse
SHIFT without extra   8 kinds   +0.134   +0.038 to +0.252    4 of 22 kinds improved   worse
SHIFT without extra  16 kinds   +0.156   +0.087 to +0.225    4 of 22 kinds improved   worse

saved figures/shift_graph.png
```

- Checked before scoring: all 110 runs finished, with the right settings, the right
  split and no uncommitted changes.
- Checked after scoring with separate code: every test RMSE above, and the 95% range of
  both SHIFT versions minus the first network at 16 kinds, agree.
- "(0.000)" is rounded. The average training error on seen kinds is between 1e-05 and
  5e-04, and matches the saved predictions.
- The ranges cover the choice of the 22 kinds. They do not separate out the effect of
  the random seed, because each repeat has its own seed and its own split.
