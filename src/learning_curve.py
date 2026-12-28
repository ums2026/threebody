import argparse
import csv
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import torch

from src.network import CorrectionNetwork
from src.training_data import descriptor_mean_std, load_set
from src.training_data_3b69 import load_3b69

parser = argparse.ArgumentParser()
parser.add_argument("repeat", type=int)
parser.add_argument("num_kinds", type=int)
parser.add_argument("--hidden", type=int, default=128)
parser.add_argument("--lr", type=float, default=0.0003)
parser.add_argument("--quick", action="store_true")
args = parser.parse_args()

REPEAT = args.repeat
NUM_KINDS = args.num_kinds
QUICK = args.quick
EPOCHS = 1 if QUICK else 200
LIMIT = 2000 if QUICK else None
BATCH = 128
NEW_PER_STEP = 16
LEARNING_RATE = args.lr
HIDDEN = args.hidden
FOLDER = "curve_quick" if QUICK else "curve"
if (HIDDEN, LEARNING_RATE) != (128, 0.0003):
    FOLDER += f"_h{HIDDEN}_lr{LEARNING_RATE}"
OUT = Path("results") / FOLDER / f"repeat{REPEAT}_kinds{NUM_KINDS:02d}"


def rmse(error):
    return (error ** 2).mean().sqrt().item()


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


# predictions.csv is written last, so it marks a finished run.
if (OUT / "predictions.csv").exists() and not QUICK:
    raise SystemExit(f"{OUT} already holds a finished run. Nothing was changed.")
OUT.mkdir(parents=True, exist_ok=True)

# Which kinds are tested, and which are added to training.
with open("data/splits/3b69_curve.csv") as file:
    split = [row for row in csv.DictReader(file) if int(row["repeat"]) == REPEAT]
test_kinds = [row["crystal"] for row in split if row["role"] == "test"]
pool = [row["crystal"] for row in split if row["role"] == "train"]
train_kinds = pool[:NUM_KINDS]
if len(train_kinds) != NUM_KINDS or set(train_kinds) & set(test_kinds):
    raise SystemExit("The split is wrong: check the number of kinds and any overlap.")

settings = {
    "repeat_and_seed": REPEAT,
    "train_kinds": train_kinds,
    "test_kinds": test_kinds,
    "epochs": EPOCHS,
    "water_batch": BATCH,
    "new_per_step": NEW_PER_STEP,
    "learning_rate": LEARNING_RATE,
    "hidden_size": HIDDEN,
    "scaling": "mean and std of water training set",
    "weights_used": "last epoch",
    "git_commit": git("rev-parse", "HEAD"),
    "uncommitted_changes": bool(git("status", "--porcelain", "--untracked-files=no")),
    "slurm_job": os.environ.get("SLURM_ARRAY_JOB_ID", os.environ.get("SLURM_JOB_ID")),
    "slurm_task": os.environ.get("SLURM_ARRAY_TASK_ID"),
}
(OUT / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")

torch.manual_seed(REPEAT)
water = load_set("train", limit=LIMIT)
validation = load_set("validation")
mean, std = descriptor_mean_std(water)

new = load_3b69()
chosen = torch.from_numpy(np.isin(new.crystal, train_kinds))
new_descriptors = new.descriptors[chosen]
new_signs = new.signs[chosen]
new_target = new.target[chosen]
print(f"water trimers: {len(water.target)}   new trimers: {len(new_target)}")

network = CorrectionNetwork(mean, std, HIDDEN)
optimizer = torch.optim.Adam(network.parameters(), lr=LEARNING_RATE)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)

log = []
for epoch in range(1, EPOCHS + 1):
    for batch in torch.randperm(len(water.target)).split(BATCH):
        prediction = network(water.descriptors[batch], water.signs)
        loss = ((prediction - water.target[batch]) ** 2).mean()

        if NUM_KINDS > 0:
            pick = torch.randperm(len(new_target))[:NEW_PER_STEP]
            prediction = network(new_descriptors[pick], new_signs[pick])
            loss = loss + ((prediction - new_target[pick]) ** 2).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    scheduler.step()

    with torch.no_grad():
        water_rmse = rmse(network(validation.descriptors, validation.signs) - validation.target)
        new_rmse = float("nan")
        if NUM_KINDS > 0:
            new_rmse = rmse(network(new_descriptors, new_signs) - new_target)
    log.append([epoch, water_rmse, new_rmse])
    if epoch == 1 or epoch % 10 == 0:
        print(f"epoch {epoch:3d}   water validation {water_rmse:.4f}   new training {new_rmse:.4f}")

torch.save(network.state_dict(), OUT / "last.pt")
with open(OUT / "log.csv", "w", newline="") as file:
    writer = csv.writer(file, lineterminator="\n")
    writer.writerow(["epoch", "water_validation_rmse", "new_training_rmse"])
    writer.writerows(log)

with torch.no_grad():
    correction = network(new.descriptors, new.signs).double()
with open(OUT / "predictions.csv", "w", newline="") as file:
    writer = csv.writer(file, lineterminator="\n")
    writer.writerow(["trimer_id", "crystal", "role", "reference", "mace", "corrected"])
    for i, crystal in enumerate(new.crystal.tolist()):
        role = "test" if crystal in test_kinds else "train" if crystal in train_kinds else "unused"
        mace = new.mace[i].item()
        writer.writerow([new.trimer_id[i], crystal, role, new.reference[i].item(), mace, mace + correction[i].item()])
print("finished")
