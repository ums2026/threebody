# data/

3B-69 geometries and coupled-cluster reference energies go here.

This directory is READ-ONLY. Nothing in the codebase writes to it.
After downloading, run:  chmod -R a-w data/3b69

Record the source and retrieval date of the dataset below.

- Source: Cuby 4 dataset page, http://cuby4.molecular.cz/dataset_3b69.html
  (`3b69_dataset.yaml`, `3b69.tar`, `3b69_geometry_dictionary.yaml`).
  Second copy of the geometries: Beran group,
  https://beran.chem.ucr.edu/software.html (`beran/3B-69_geometries.tar.gz`).
- Retrieved: 2026-12-25 (file timestamps). Re-downloaded 2026-12-26 to compare:
  SHA-256 matched for all four files.
- Reference: Řezáč, Huang, Hobza, Beran, J. Chem. Theory Comput. 2015,
  doi:10.1021/acs.jctc.5b00281

## Contents

69 trimers: 23 crystals, 3 trimers each (`01a` ... `23c`).

- `3b69/geometries/*.xyz`: extracted from `3b69.tar`. Coordinates in angstrom.
- `3b69/3b69_dataset.yaml`: energies, in the `reference_value` fields.

Both geometry archives agree to within 2e-4 angstrom, with the same atom order.
Atoms are listed one monomer after another. In every trimer except `03b` and
`03c` (two methanols and one ethyne) the three blocks have identical element
order. `03a` is three methanols.

## Energies

- Quantity: the three-body energy only, not the total interaction energy.
- Units: kcal/mol. The YAML file does not state this. Evidence: page 3 of the
  2015 paper's supporting information lists water a, b, c as -1.386, 1.084,
  -2.416 kcal/mol (read by the author), matching `reference_value` for `01a`,
  `01b`, `01c`. On 2026-12-27 all 69 reference
  energies and dispersion groups were compared with the supporting information by
  a script that read the text of the PDF, run by Claude in a separate chat. All
  match.
- Sign convention: from Cuby's `threebody` protocol,
  dE3 = E(ABC) - E(AB) - E(BC) - E(CA) + E(A) + E(B) + E(C).
  Negative means the three-body term stabilizes the trimer.
- Method: CCSD(T)/CBS, frozen core, counterpoise-corrected (Cuby's default is
  to compute every subsystem in the full trimer basis).
- Groups L/M/H: the source's low/medium/high dispersion contribution
  (27/21/21 trimers).

## SHA-256

    7e372ee0fa66264ffbc29e93f5e8f531a361dd5e515fd681dab42371a004417a  3b69.tar
    780a06ef55b70d755f136349fa37d2176ea02b184f28fbccaddc09143bc1f69b  3b69_dataset.yaml
    8375c34848929be5aca31ece476e5341c081eddc02f10a90c0bd505d7d2e587a  3b69_geometry_dictionary.yaml
    5e1edb76df7ffd0a84ba73bb7a3dbdc8296309ade1e85c0958ebc7a6cd04467b  beran/3B-69_geometries.tar.gz

# data/qaqua/ (water trimers, separate from 3B-69)

- Source: https://github.com/jmbowma/q-AQUA, `3b_data.xyz`, commit
  `bea3a16163e8232d44165b76a52d6a633b202d5b`. Retrieved 2026-12-26.
- Reference: Yu et al., J. Phys. Chem. Lett. 2022, doi:10.1021/acs.jpclett.2c00966
- Contents: 45,332 water trimers. Load with `src/qaqua.py`.
- Stated by the source README: energies in hartree, coordinates in angstrom, atom
  order H H H H H H O O O, method BSSE-corrected CCSD(T)-F12a/aVTZ.
- `src/qaqua.py` converts to kcal/mol. Convert nowhere else.
- SHA-256: `a86e82967ba9045d92a0a387f981c543dd7cb1cf478464a06b5e57b4e2452b10`
