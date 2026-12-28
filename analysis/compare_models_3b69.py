"""Compare the three-body errors of several MACE models on 3B-69, in kcal/mol.

Prints two tables and saves them in reports/3b69_model_comparison.md:
1. each model's RMSE and average signed error;
2. each model's RMSE minus that of MACE-OFF23 medium.

Error = model minus reference. "Guessing zero" predicts 0 for every trimer. The
95% ranges come from resampling the 22 non-water kinds (crystals 02 to 23) with
replacement, 10,000 times, seed 0, 2.5th to 97.5th percentile. This is the method
of analysis/main_graph.py. All models use the same resamples, so differences are
paired. There is no range for water, which is one kind with 3 trimers.

Stops before scoring any other model if MACE-OFF23 medium is not 0.299 on the 66.

Run from the project folder:  .venv/bin/python -m analysis.compare_models_3b69
"""

import subprocess

import numpy as np

from analysis.mace_error import rmse
from analysis.mace_error_3b69 import ROOT, load_mace, load_reference, match

BASELINE = "MACE-OFF23 medium"
KNOWN_RMSE = "0.299"
ZERO = "Guessing zero"
MODELS = {  # row name -> (folder in results/, model_version saved in the file)
    "MACE-OFF23 small": ("3b69_mace/MACE-OFF23_small", "MACE-OFF23_small"),
    BASELINE: ("3b69_mace/medium", "MACE-OFF23_medium"),
    "MACE-OFF23 large": ("3b69_mace/MACE-OFF23_large", "MACE-OFF23_large"),
    "MACE-OFF24 medium": ("3b69_mace/MACE-OFF24_medium", "MACE-OFF24_medium"),
    "MACE-POLAR-1 medium": ("3b69_polar/medium", "MACE-POLAR-1-M"),
}
KINDS = [f"{number:02d}" for number in range(2, 24)]  # 01 is water
OUT = ROOT / "reports" / "3b69_model_comparison.md"


def load_errors(name, reference):
    """Return (errors on the 66 as 22 kinds x 3 trimers, errors on the 3 waters)."""
    folder, version = MODELS[name]
    path = ROOT / "results" / folder / "all_trimers.npz"
    with np.load(path) as saved:
        if str(saved["model_version"]) != version:
            raise ValueError(f"{path} holds {saved['model_version']}, not {version}")
        if saved["energies"].shape != (69, 7) or not np.isfinite(saved["energies"]).all():
            raise ValueError(f"{path} does not hold 483 finite energies")
    return by_kind(match(load_mace(path), reference), "error")


def by_kind(rows, key):
    water = np.array([r[key] for r in rows if r["id"][:2] == "01"])
    other = np.array([[r[key] for r in rows if r["id"][:2] == kind] for kind in KINDS])
    if water.shape != (3,) or other.shape != (22, 3):
        raise ValueError("expected 3 water trimers and 22 other kinds of 3 trimers")
    if {r["id"][:2] for r in rows if r["molecule"] == "water"} != {"01"}:
        raise ValueError("crystal 01 is not the only water")
    return other, water


def main():
    reference = load_reference()
    errors = {BASELINE: load_errors(BASELINE, reference)}
    baseline_rmse = rmse(errors[BASELINE][0].ravel())
    if f"{baseline_rmse:.3f}" != KNOWN_RMSE:
        raise SystemExit(f"STOP: {BASELINE} gives {baseline_rmse:.6f} on the 66, not {KNOWN_RMSE}")
    print(f"{BASELINE} on the 66: {baseline_rmse:.6f}, still {KNOWN_RMSE}\n")

    errors = {name: errors.get(name) or load_errors(name, reference) for name in MODELS}
    true = by_kind([{"id": i, "molecule": "water" if i[:2] == "01" else "", "reference": e}
                    for i, (_, e) in reference.items()], "reference")
    errors[ZERO] = (-true[0], -true[1])

    samples = np.random.default_rng(0).integers(0, 22, size=(10000, 22))  # whole kinds
    resampled = {name: np.sqrt((other ** 2).mean(axis=1)[samples].mean(axis=1))
                 for name, (other, _) in errors.items()}

    lines = ["| Model | RMSE, 66 non-water | 95% range | RMSE, 3 water | Average signed error, 66 |",
             "|---|---|---|---|---|"]
    for name, (other, water) in errors.items():
        low, high = np.percentile(resampled[name], [2.5, 97.5])
        lines.append(f"| {name} | {rmse(other.ravel()):.3f} | {low:.3f} to {high:.3f} | "
                     f"{rmse(water):.3f} | {other.mean():+.3f} |")
    table1 = "\n".join(lines)

    lines = [f"| Model | RMSE minus {BASELINE}, 66 non-water | 95% range of difference |", "|---|---|---|"]
    for name, (other, _) in errors.items():
        if name != BASELINE:
            low, high = np.percentile(resampled[name] - resampled[BASELINE], [2.5, 97.5])
            lines.append(f"| {name} | {rmse(other.ravel()) - baseline_rmse:+.3f} | {low:+.3f} to {high:+.3f} |")
    table2 = "\n".join(lines)

    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()

    commit = git("rev-parse", "--short", "HEAD")
    edited = bool(git("status", "--porcelain", "--untracked-files=no"))
    OUT.write_text(f"""# MACE models on 3B-69: three-body errors

Made by `analysis/compare_models_3b69.py` at commit `{commit}` (tracked files edited: {edited}).
All values in kcal/mol. Error = model minus reference.

95% ranges: the 22 non-water kinds are resampled whole, 10,000 times, seed 0,
as in `analysis/main_graph.py`. Every model uses the same resamples. The water
column has no range, because it is one kind with 3 trimers.

## Table 1: error of each model

{table1}

## Table 2: difference from {BASELINE}

Negative means a lower RMSE than {BASELINE}.

{table2}
""")
    print(f"{table1}\n\n{table2}\n\nwrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
