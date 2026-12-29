# Decision log

Newest first. Each entry says what was known when it was written.

## 2026-12-29: Polarizabilities of exactly zero
"Polarizabilities of exactly zero are kept, and the formula now handles them (21 atoms in 9 trimers). Other atoms' results do not change. Decided before any 3B-69 or TRIAD error was seen. Zero can mean the fit could not tell neighboring atoms apart, not that the atom has no electrons to shift."

## 2026-12-28: Close water trimers stay in
"Water trimers with atoms of different molecules closer than 1.4 angstrom stay in (229 of 34,845). The 1.4 limit was only a guess to catch loader mistakes. In about 1,400 made-up water trimers with contacts of 1.0 to 1.9 angstrom, checked outside this repository, polarization stayed smooth and its largest size was 2.8 kcal/mol. Decided before any TRIAD result."

## 2026-12-28: The physics model (field) and TRIAD, written before their results
"The physics model and TRIAD.
- The physics model takes its inputs from a quantum calculation on each single molecule (PBE0, aug-cc-pVTZ), not from MACE-MDP. Reason: MACE-MDP puts almost nothing in the atomic charges and gives no polarizability for each atom.
- Each atom's share of the polarizability is fitted to how the potential around the molecule changes in an electric field. Reason: in tests outside this repository, published shares (Thole/AMOEBA) made a ring of three close waters far too strong (-4.42 kcal/mol, Hartree-Fock -1.98). Fitted shares gave -2.56. Only water energies were used for this choice.
- Main physics model, "field": polarization + dispersion. Nothing in it is fitted to three-body energies.
- Second physics model, "field_exchange": the same plus three-body exchange from frozen molecules. It needs a quantum step on the whole trimer, so it is reported separately.
- Settings are fixed: damping 0.39 (AMOEBA), dispersion damping from Huang and Beran 2015. They will not change after seeing 3B-69 errors.
- TRIAD = field + gate x network. The network is SHIFT's, with SHIFT's settings (learning rate 0.001, 200 epochs). It learns reference minus field on 5,000 water trimers plus 0, 2, 4, 8 or 16 new kinds, using the same 11 splits as before.
- The gate is 1 on familiar trimers and falls to 0 on strange ones. How fast it falls is chosen by hiding some training kinds in turn. Test kinds are never used for this. With 0 new kinds there is nothing to choose with, so TRIAD is physics alone.
- Rule: one model beats another only if the whole 95% range of the difference in RMSE is below zero (22 non-water kinds, whole kinds resampled 10,000 times, seed 0).
- Main test for the physics: field against MACE medium. Go-ahead mark: RMSE below 0.15.
- Main test for TRIAD: TRIAD against field, at 16 new kinds. Everything else is a secondary comparison.
- TRIAD trains tonight whatever the physics scores, because the computing time is free. If field is not below 0.15, the TRIAD result is exploratory.
- No predictions were made for these results. This is a one-time exception, decided before any of them were seen."

## 2026-12-28: Small first network (control)
"Small first network (control), written before any of its test errors were calculated.
- Hidden size 22, 6,183 weights. SHIFT has 6,240.
- The learning rate is chosen by the rule used for SHIFT: 0.0003, 0.001 or 0.003 by water validation RMSE at the last epoch, 0 new kinds, seed 0. If two are within 0.001, use the smaller.
- My prediction: with 16 new kinds its RMSE will be greater than 0.299, because it is a small first network and it may still struggle on new molecules.
- How we will read it at 16 new kinds: small minus the first network shows the effect of size. SHIFT minus small compares the two designs at the same size. SHIFT's inputs and scaling both differ, so this cannot separate those two. We claim a difference only if the whole 95% range is on one side of zero."
- Known when this was written: the test results with 16 new kinds of the first network
  (RMSE 0.287) and SHIFT (0.297), and MACE's 0.299.

## 2026-12-28: SHIFT on unseen kinds
"SHIFT on unseen kinds, written before any test error was calculated.
- My prediction: with 16 new kinds, SHIFT's RMSE will be 0.25, because 16 kinds is still very few.
- Main version: SHIFT with extra, learning rate 0.001. It was better on water validation (0.0484 against 0.0840). The version without extra (learning rate 0.0003) is an ablation.
- Main test: SHIFT minus the first network at 16 new kinds. It is a win only if the whole 95% range is below zero, resampling whole kinds. The same rule applies against MACE.
- Control planned in advance: a small version of the first network with hidden size 22 (6,183 weights, close to SHIFT's 6,240), to separate the effect of size from the effect of the inputs. It will be run whatever SHIFT's result is.
- Known difference: SHIFT's inputs are scaled with water and the new training kinds. The first network's were scaled with water only."
- Known when this was written: the author had already seen the first network's test
  results (RMSE 0.384 with 0 new kinds and 0.287 with 16). "Any test error" above
  means any test error of SHIFT.

## 2026-12-28: SHIFT settings and learning rate rule, written before the runs
"SHIFT settings: hidden size 32 and squeezed size 16 are fixed in advance. The learning rate is chosen from 0.0003, 0.001 and 0.003 by the lowest water validation RMSE at the last epoch, separately with and without extra, using 0 new kinds and seed 0. If two are within 0.001, use the smaller learning rate. No 3B-69 result is used for this choice."

## 2026-12-27: Prediction for MACE-POLAR-1 medium on 3B-69, made before running it
"My prediction for MACE-POLAR-1's error on the 66 trimers is 0.17 kcal/mol, because it includes polarization, but published tests show it still gets the effect of neighbors partly wrong. Based on a literature check with Claude, made before seeing any results."
- Known when this was written: as in the entry below. MACE-OFF24 medium has since been
  run from its downloaded file, but no errors have been calculated for it.

## 2026-12-27: Predictions for more MACE models on 3B-69, made before running them
"For Set A (MACE-OFF23 small and large, plus MACE-OFF24, on 3B-69) The most accurate of these will be MACE-OFF24 medium (about 0.25), because it has the longest cutoff and more training data. Large will be close to medium, and small will be worst. For Set B (MACE-POLAR-1 on 3B-69) My prediction for MACE-POLAR-1's error on the 66 trimers is 0.17 kcal/mol, because it includes polarization, but published tests show it still gets the effect of neighbors partly wrong."
- Known when this was written: medium MACE-OFF23 had already been run on 3B-69 and
  compared with the reference energies. None of the models named above had been.
- MACE-OFF24 medium was not run: mace 0.3.17 does not list it.

## 2026-12-27: Predictions made before calculating errors
"I predict MACE's RMSE on the 66 non-water trimers in 3B-69 will be about 0.1
kcal/mol, lower than water's 0.18, because squeezed and distorted trimers are
harder to predict."

2026-12-27, before running the water-trained networks on 3B-69:
"I think the water-only network will make MACE better on the 66 new trimers,
because of the hydrogen bonds."
- No number was given with this prediction.
- Rule, set before running the test: a trimer counts as a hydrogen bond donor if
  any H in it is bonded to O or N, using the bond rule below. If the reason is
  right, donors should improve more than non-donors.

## 2026-12-27: Prediction, made before calculating any errors
"I predict MACE's validation RMSE on water will be 0.1 to 0.25 kcal/mol,
because MACE was trained on accurate quantum calculations."

## 2026-12-27: MACE runs and held-out molecules
Decided 2026-12-26, logged 2026-12-27.
- MACE runs in float64. Why: a three-body energy of a few kcal/mol is what is left
  after subtracting totals near 144,000 kcal/mol. At that size float32 can only
  step by about 0.011 kcal/mol (0.0005 eV, because MACE works in eV); float64
  steps by about 2e-11 kcal/mol (9e-13 eV).
- MACE runs on the q-AQUA train and validation sets only, not test or far.
- MACE is frozen. A new network is trained on its descriptors.
- Whole kinds of molecules are held out. Neutral 3BHET and S22(3) are the sealed
  final exam.
- The q-AQUA test set is a random split of water trimers, so it tests new
  arrangements of water, not new kinds of molecules.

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

## 2026-12-27: Learning curve, written before calculating any test errors
- Prediction: my network will need more than 16 new kinds before it beats MACE, because
  otherwise it will just learn recognizable patterns and not generalize.
- Rule: it beats MACE only if its RMSE over all test predictions is lower and the
  95% range of the difference is entirely below zero, resampling whole kinds.
