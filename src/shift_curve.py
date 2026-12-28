"""Train SHIFT on water plus some new kinds. It never prints an error on test kinds."""
import argparse
import csv
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import torch

from src.shift_data import scales, shifts_3b69, water_shifts
from src.shift_network import ShiftNetwork
from src.training_data import load_set
from src.training_data_3b69 import load_3b69

parser = argparse.ArgumentParser()
parser.add_argument("repeat", type=int)
parser.add_argument("num_kinds", type=int)
parser.add_argument("learning_rate", type=float)
parser.add_argument("--no-extra", action="store_true")
parser.add_argument("--quick", action="store_true")
args = parser.parse_args()

EPOCHS = 2 if args.quick else 200
LIMIT = 2000 if args.quick else None
BATCH = 128
NEW_PER_STEP = 16
VERSION = "product" if args.no_extra else "extra"
FOLDER = "shift_quick" if args.quick else "shift"
OUT = Path("results") / FOLDER / f"{VERSION}_lr{args.learning_rate}" / f"repeat{args.repeat}_kinds{args.num_kinds:02d}"


def rmse(error):
    return (error ** 2).mean().sqrt().item()


def git(*words):
    return subprocess.run(["git", *words], capture_output=True, text=True, check=True).stdout.strip()


if (OUT / "predictions.csv").exists() and not args.quick:
    raise SystemExit(f"{OUT} already holds a finished run. Nothing was changed.")
OUT.mkdir(parents=True, exist_ok=True)

# The same split file as the first network, so the comparison is fair.
with open("data/splits/3b69_curve.csv") as file:
    split = [row for row in csv.DictReader(file) if int(row["repeat"]) == args.repeat]
test_kinds = [row["crystal"] for row in split if row["role"] == "test"]
pool = [row["crystal"] for row in split if row["role"] == "train"]
train_kinds = pool[: args.num_kinds]
if len(train_kinds) != args.num_kinds or set(train_kinds) & set(test_kinds):
    raise SystemExit("The split is wrong: check the number of kinds and any overlap.")

torch.manual_seed(args.repeat)
water = load_set("train", limit=LIMIT)
validation = load_set("validation")
water_x, water_y = water_shifts(water), water.target
validation_x, validation_y = water_shifts(validation), validation.target
del water, validation

new = load_3b69()
new_x = shifts_3b69(new)
chosen = torch.from_numpy(np.isin(new.crystal, train_kinds))
train_x, train_y = new_x.pick(chosen), new.target[chosen]
print(f"water trimers: {len(water_y)}   new trimers: {len(train_y)}")

change_scale, extra_scale = scales(water_x, train_x if args.num_kinds else None)
network = ShiftNetwork(change_scale, extra_scale, use_extra=not args.no_extra)
optimizer = torch.optim.Adam(network.parameters(), lr=args.learning_rate)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)

settings = {
    "model": "ShiftNetwork",
    "use_extra": not args.no_extra,
    "weights": sum(p.numel() for p in network.parameters()),
    "repeat_and_seed": args.repeat,
    "train_kinds": train_kinds,
    "test_kinds": test_kinds,
    "epochs": EPOCHS,
    "water_batch": BATCH,
    "new_per_step": NEW_PER_STEP,
    "learning_rate": args.learning_rate,
    "scaling": "typical size of each change in the training data, water and new equally",
    "weights_used": "last epoch",
    "git_commit": git("rev-parse", "HEAD"),
    "uncommitted_changes": bool(git("status", "--porcelain", "--untracked-files=no")),
    "slurm_job": os.environ.get("SLURM_ARRAY_JOB_ID", os.environ.get("SLURM_JOB_ID")),
    "slurm_task": os.environ.get("SLURM_ARRAY_TASK_ID"),
}
(OUT / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")

log = []
for epoch in range(1, EPOCHS + 1):
    for batch in torch.randperm(len(water_y)).split(BATCH):
        loss = ((network(*water_x.pick(batch)) - water_y[batch]) ** 2).mean()
        if args.num_kinds > 0:
            pick = torch.randperm(len(train_y))[:NEW_PER_STEP]
            loss = loss + ((network(*train_x.pick(pick)) - train_y[pick]) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    scheduler.step()

    with torch.no_grad():
        water_rmse = rmse(network(*validation_x) - validation_y)
        new_rmse = rmse(network(*train_x) - train_y) if args.num_kinds > 0 else float("nan")
    if not np.isfinite(water_rmse):
        raise SystemExit(f"epoch {epoch}: the network broke (NaN or infinity)")
    log.append([epoch, water_rmse, new_rmse])
    if epoch == 1 or epoch % 10 == 0:
        print(f"epoch {epoch:3d}   water validation {water_rmse:.4f}   new training {new_rmse:.4f}", flush=True)

torch.save(network.state_dict(), OUT / "last.pt")
with open(OUT / "log.csv", "w", newline="") as file:
    writer = csv.writer(file, lineterminator="\n")
    writer.writerow(["epoch", "water_validation_rmse", "new_training_rmse"])
    writer.writerows(log)

with torch.no_grad():
    correction = network(*new_x).double()
with open(OUT / "predictions.csv", "w", newline="") as file:
    writer = csv.writer(file, lineterminator="\n")
    writer.writerow(["trimer_id", "crystal", "role", "reference", "mace", "corrected"])
    for i, crystal in enumerate(new.crystal.tolist()):
        role = "test" if crystal in test_kinds else "train" if crystal in train_kinds else "unused"
        mace = new.mace[i].item()
        writer.writerow([new.trimer_id[i], crystal, role, new.reference[i].item(), mace, mace + correction[i].item()])
print("finished")
