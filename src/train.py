import csv
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import torch

from src.network import CorrectionNetwork
from src.training_data import descriptor_mean_std, load_set

EPOCHS = 200
BATCH = 128
LEARNING_RATE = float(sys.argv[2])
HIDDEN = int(sys.argv[1])
SEED = int(sys.argv[3])
OUT = Path("results/sweep") / f"h{HIDDEN}_lr{LEARNING_RATE}_seed{SEED}"


def rmse(error):
    return (error ** 2).mean().sqrt().item()


def git(*args):
    """Run git in this repository and return what it prints."""
    folder = Path(__file__).resolve().parent
    result = subprocess.run(["git", *args], cwd=folder, capture_output=True, text=True, check=True)
    return result.stdout.strip()


def slurm_job():
    """Return the job number, as array_task for array jobs, or None outside Slurm."""
    if "SLURM_ARRAY_JOB_ID" in os.environ:
        return f"{os.environ['SLURM_ARRAY_JOB_ID']}_{os.environ['SLURM_ARRAY_TASK_ID']}"
    return os.environ.get("SLURM_JOB_ID")


# log.csv is written last, so it marks a finished run.
if (OUT / "log.csv").exists():
    raise SystemExit(f"{OUT} already holds a finished run. Nothing was changed.")

settings = {
    "epochs": EPOCHS,
    "batch_size": BATCH,
    "learning_rate": LEARNING_RATE,
    "hidden_size": HIDDEN,
    "seed": SEED,
    "learning_rate_schedule": f"cosine annealing to 0 over {EPOCHS} epochs",
    "git_commit": git("rev-parse", "HEAD"),
    "uncommitted_changes": bool(git("status", "--porcelain", "--untracked-files=no")),
    "start_time": datetime.now().astimezone().isoformat(timespec="seconds"),
    "slurm_job": slurm_job(),
}

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
torch.manual_seed(SEED)

train = load_set("train")
validation = load_set("validation")
mean, std = descriptor_mean_std(train)

network = CorrectionNetwork(mean, std, HIDDEN)
optimizer = torch.optim.Adam(network.parameters(), lr=LEARNING_RATE)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)

print(f"MACE alone:         {rmse(validation.target):.4f}")
print(f"average shift only: {rmse(validation.target - train.target.mean()):.4f}")

best = float("inf")
rows = []
for epoch in range(1, EPOCHS + 1):
    total = 0.0
    for batch in torch.randperm(len(train.target)).split(BATCH):
        prediction = network(train.descriptors[batch], train.signs)
        loss = ((prediction - train.target[batch]) ** 2).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total += loss.item() * len(batch)

    scheduler.step()
    train_rmse = (total / len(train.target)) ** 0.5
    with torch.no_grad():
        prediction = network(validation.descriptors, validation.signs)
    val_rmse = rmse(prediction - validation.target)
    rows.append([epoch, train_rmse, val_rmse])

    if val_rmse < best:
        best = val_rmse
        torch.save(network.state_dict(), OUT / "best.pt")
    if epoch == 1 or epoch % 5 == 0:
        print(f"epoch {epoch:3d}   train {train_rmse:.4f}   validation {val_rmse:.4f}")

with open(OUT / "log.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["epoch", "train_rmse", "validation_rmse"])
    writer.writerows(rows)

print(f"best validation RMSE: {best:.4f}")
