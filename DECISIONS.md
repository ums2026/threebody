# Decision log

Newest first. Rules below were set before running MACE or training any model.

## 2026-12-26: model
- Medium MACE-OFF23, chosen for its longer range and acceptable run time, before
  calculating any errors.

## 2026-12-26: q-AQUA split
- Keep trimers with three separate waters and all O-H bonds 0.75-1.25 A.
  Why: the question is about separate, whole molecules. Shape only, not error.
- Keep one copy of repeated geometries, so none is in both training and test.
- O-O above 6.3 A is a separate "far" test (about the farthest 10%).
- The rest: 80% train, 10% validation, 10% test, seed 0.
- To do: check whether main results change without the shape filter.

## 2026-12-26: bond rule
- Bonded if closer than summed covalent radii + 0.4 A. All 69 trimers in 3B-69
  give three molecules at 0.3, 0.4 and 0.45 A.
