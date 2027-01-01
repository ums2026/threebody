"""Three-body exchange for one 3B-69 trimer. It uses no reference energies."""
import argparse
import json
import os
from pathlib import Path

from pyscf import lib

from src.exchange import three_body_exchange
from src.geometry_3b69 import load_geometries

parser = argparse.ArgumentParser()
parser.add_argument("number", type=int, help="0 to 68")
parser.add_argument("--basis", default="aug-cc-pvdz")
args = parser.parse_args()
lib.num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 2)))

trimer = load_geometries()[args.number]
OUT = Path("results/exchange_3b69") / args.basis / f"{trimer.trimer_id}.json"
if OUT.exists():
    raise SystemExit(f"{OUT} already exists. Nothing was changed.")
energy = three_body_exchange(trimer.elements, trimer.positions, trimer.molecule, args.basis)
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps({"trimer_id": str(trimer.trimer_id), "exchange": float(energy)}) + "\n")
print(f"{trimer.trimer_id} finished")
