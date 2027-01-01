"""FIELD: three-body energy from physics alone. Nothing is trained, no error is printed.

field           polarization + dispersion, from single molecules only (the main model)
field_exchange  the same plus exchange, which needs a quantum step on the whole trimer
"""
import csv
import json
from pathlib import Path

import numpy as np

from src.dispersion import three_body_dispersion
from src.polarization import three_body_polarization

IN = Path("results/monomers_3b69/aug-cc-pvtz")
EXCHANGE = Path("results/exchange_3b69/aug-cc-pvdz")
OUT = Path("results/field/predictions.csv")

if OUT.exists():
    raise SystemExit(f"{OUT} already exists. Nothing was changed.")
files = sorted(IN.glob("*.npz"))
if len(files) != 69:
    raise SystemExit(f"Expected 69 finished trimers, found {len(files)}")

with_exchange = len(list(EXCHANGE.glob("*.json"))) == 69
if not with_exchange:
    print("Some exchange jobs are missing, so field_exchange is left out")

rows = []
for path in files:
    t = np.load(path)
    polarization = three_body_polarization(
        t["positions"], t["charges"], t["dipoles"], t["polarizabilities"], t["molecule"])
    dispersion = three_body_dispersion(
        t["elements"].tolist(), t["positions"], t["polarizabilities"], t["molecule"])
    name = str(t["trimer_id"])
    field = polarization + dispersion
    row = [name, str(t["crystal"]), polarization, dispersion, field]
    if with_exchange:
        exchange = json.loads((EXCHANGE / f"{name}.json").read_text())["exchange"]
        row += [exchange, field + exchange]
    rows.append(row)
if not np.isfinite([row[2:] for row in rows]).all():
    raise SystemExit("A prediction is NaN or infinity")

OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w", newline="") as file:
    writer = csv.writer(file, lineterminator="\n")
    names = ["trimer_id", "crystal", "polarization", "dispersion", "field"]
    writer.writerow(names + (["exchange", "field_exchange"] if with_exchange else []))
    writer.writerows(rows)
print(f"saved {len(rows)} predictions to {OUT}")
