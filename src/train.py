import csv
import sys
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


OUT.mkdir(parents=True, exist_ok=True)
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
