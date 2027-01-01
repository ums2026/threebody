"""Train TRIAD = physics + gate x network. It never prints an error on test kinds."""
import argparse
import csv
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import torch

from src.shift_data import scales
from src.shift_network import ShiftNetwork
from src.triad_data import load_new, load_water, pick
from src.trust import choose_reach, distance, gate

parser = argparse.ArgumentParser()
parser.add_argument("repeat", type=int)
parser.add_argument("num_kinds", type=int)
parser.add_argument("--quick", action="store_true")
args = parser.parse_args()

# The same settings as SHIFT, which were chosen on water. Nothing new is tuned here.
LEARNING_RATE = 0.001
EPOCHS = 2 if args.quick else 200
BATCH = 128
NEW_PER_STEP = 16
FOLDS = 4
OUT = Path("results") / ("triad_quick" if args.quick else "triad") / f"repeat{args.repeat}_kinds{args.num_kinds:02d}"


def rmse(error):
    return (error.double() ** 2).mean().sqrt().item()


def git(*words):
    return subprocess.run(["git", *words], capture_output=True, text=True, check=True).stdout.strip()


def train(water, new, seed, log=None):
    """Teach a new network what the physics misses, on water and (if given) new kinds."""
    torch.manual_seed(seed)
    network = ShiftNetwork(*scales(water.shifts, new.shifts if new else None))
    optimizer = torch.optim.Adam(network.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)
    for epoch in range(1, EPOCHS + 1):
        for batch in torch.randperm(len(water.missing)).split(BATCH):
            loss = ((network(*water.shifts.pick(batch)) - water.missing[batch]) ** 2).mean()
            if new:
                some = torch.randperm(len(new.missing))[:NEW_PER_STEP]
                loss = loss + ((network(*new.shifts.pick(some)) - new.missing[some]) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()
        if not torch.isfinite(loss):
            raise SystemExit(f"epoch {epoch}: the network broke (NaN or infinity)")
        if log is not None:
            with torch.no_grad():
                log.append([epoch, rmse(network(*validation.shifts) - validation.missing),
                            rmse(network(*new.shifts) - new.missing) if new else float("nan")])
    return network


if (OUT / "predictions.csv").exists() and not args.quick:
    raise SystemExit(f"{OUT} already holds a finished run. Nothing was changed.")
OUT.mkdir(parents=True, exist_ok=True)

with open("data/splits/3b69_curve.csv") as file:
    split = [row for row in csv.DictReader(file) if int(row["repeat"]) == args.repeat]
test_kinds = [row["crystal"] for row in split if row["role"] == "test"]
train_kinds = [row["crystal"] for row in split if row["role"] == "train"][: args.num_kinds]
if len(train_kinds) != args.num_kinds or set(train_kinds) & set(test_kinds):
    raise SystemExit("The split is wrong: check the number of kinds and any overlap.")

water, validation = load_water()
saved, everything = load_new()
crystal = np.asarray(saved.crystal).astype(str)


def rows_of(kinds):
    return torch.from_numpy(np.flatnonzero(np.isin(crystal, kinds)))


print(f"water trimers: {len(water.missing)}   new trimers: {len(rows_of(train_kinds))}", flush=True)

# Step 1: choose the gate. Hide some training kinds, train on the rest, and see how far to trust it.
reach, times = 0.0, 0.0  # with no new kinds there is nothing to choose with, so physics only
if train_kinds:
    far, correction, missing = [], [], []
    for fold in range(min(FOLDS, len(train_kinds))):
        hidden_kinds = train_kinds[fold::FOLDS]
        kept = [kind for kind in train_kinds if kind not in hidden_kinds]
        known = pick(everything, rows_of(kept)) if kept else None
        hidden = pick(everything, rows_of(hidden_kinds))
        network = train(water, known, seed=1000 * (fold + 1) + args.repeat)
        familiar = torch.cat([water.average, known.average]) if known else water.average
        far.append(distance(hidden.average, familiar))
        with torch.no_grad():
            correction.append(network(*hidden.shifts))
        missing.append(hidden.missing)
        print(f"hidden group {fold + 1} finished", flush=True)
    reach, times = choose_reach(torch.cat(far), torch.cat(correction), torch.cat(missing))

# Step 2: train the final network on all the training kinds.
new = pick(everything, rows_of(train_kinds)) if train_kinds else None
log = []
network = train(water, new, seed=args.repeat, log=log)
familiar = torch.cat([water.average, new.average]) if new else water.average
trust = gate(distance(everything.average, familiar), reach)
with torch.no_grad():
    correction = network(*everything.shifts).double()

settings = {
    "model": "TRIAD: field + gate x ShiftNetwork",
    "weights": sum(p.numel() for p in network.parameters()),
    "repeat_and_seed": args.repeat,
    "train_kinds": train_kinds,
    "test_kinds": test_kinds,
    "water_training_trimers": len(water.missing),
    "epochs": EPOCHS,
    "learning_rate": LEARNING_RATE,
    "water_batch": BATCH,
    "new_per_step": NEW_PER_STEP,
    "gate_reach": reach if np.isfinite(reach) else "infinite",
    "gate_times_typical": times if np.isfinite(times) else "infinite",
    "water_validation_field": rmse(validation.missing),
    "water_validation_corrected": log[-1][1],
    "git_commit": git("rev-parse", "HEAD"),
    "uncommitted_changes": bool(git("status", "--porcelain", "--untracked-files=no")),
    "slurm_job": os.environ.get("SLURM_ARRAY_JOB_ID", os.environ.get("SLURM_JOB_ID")),
    "slurm_task": os.environ.get("SLURM_ARRAY_TASK_ID"),
}
(OUT / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
torch.save(network.state_dict(), OUT / "last.pt")
with open(OUT / "log.csv", "w", newline="") as file:
    writer = csv.writer(file, lineterminator="\n")
    writer.writerow(["epoch", "water_validation_rmse", "new_training_rmse"])
    writer.writerows(log)
with open(OUT / "predictions.csv", "w", newline="") as file:
    writer = csv.writer(file, lineterminator="\n")
    writer.writerow(["trimer_id", "crystal", "role", "reference", "mace", "field", "correction", "gate", "no_gate", "triad"])
    for i, kind in enumerate(crystal.tolist()):
        role = "test" if kind in test_kinds else "train" if kind in train_kinds else "unused"
        field, change, trusted = everything.field[i].item(), correction[i].item(), trust[i].item()
        writer.writerow([saved.trimer_id[i], kind, role, float(saved.reference[i]), float(saved.mace[i]),
                         field, change, trusted, field + change, field + trusted * change])
print("finished")
