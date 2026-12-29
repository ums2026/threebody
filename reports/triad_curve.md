RMSE on unseen kinds (kcal/mol).  MACE 0.299   physics alone 0.170

kinds                SHIFT  TRIAD without gate               TRIAD
    0                0.407               0.169               0.170
    2                0.371               0.174               0.170
    4                0.356               0.162               0.149
    8                0.332               0.161               0.147
   16                0.297               0.187               0.157

Main test, 16 kinds:
TRIAD minus physics alone              -0.013   -0.036 to +0.015   14 of 22 kinds improved   not clear

Other comparisons, 16 kinds:
TRIAD minus MACE                       -0.143   -0.209 to -0.073   19 of 22 kinds improved   better
TRIAD minus SHIFT                      -0.141   -0.196 to -0.086   20 of 22 kinds improved   better
TRIAD minus TRIAD without gate         -0.031   -0.057 to -0.005   16 of 22 kinds improved   better
TRIAD without gate minus physics       +0.018   -0.023 to +0.061   10 of 22 kinds improved   not clear

Gate chosen in the 11 repeats (0 = physics only, infinite = no gate), and water validation RMSE:
    0 kinds   gate {'0.0': 11}   water: physics 0.199, corrected 0.077
    2 kinds   gate {'0.0': 5, '1.0': 2, '2.0': 1, 'infinite': 3}   water: physics 0.199, corrected 0.074
    4 kinds   gate {'0.0': 2, '0.5': 2, '1.0': 4, '2.0': 2, 'infinite': 1}   water: physics 0.199, corrected 0.076
    8 kinds   gate {'0.5': 4, '1.0': 4, '2.0': 3}   water: physics 0.199, corrected 0.073
   16 kinds   gate {'0.0': 1, '0.5': 6, '1.0': 4}   water: physics 0.199, corrected 0.074

saved figures/triad_graph.png
