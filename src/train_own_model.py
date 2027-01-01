"""Train GraphNetwork on water three-body energies, straight from atom positions.

Check first:  python -m src.train_own_model --ten
Full run:     python -m src.train_own_model --rounds 3 --lr 0.001
"""
import argparse
import csv
import json
import os
import subprocess
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from src.geometry_water import load_water_geometries
from src.own_model import GraphNetwork
from src.qaqua import load_qaqua
from src.run_qaqua_mace import trimers_in

NUMBER = {"H": 1, "O": 8}


class Water(NamedTuple):
    index: torch.Tensor  # place in the q-AQUA file
    elements: torch.Tensor  # (trimers, 9)
    positions: torch.Tensor  # (trimers, 9, 3), angstrom
    molecule: torch.Tensor  # (trimers, 9), 0 to 2
    energy: torch.Tensor  # (trimers,), reference three-body energy, kcal/mol

    def pick(self, rows):
        return Water(*[part[rows] for part in self])


def load(name, count=None):
    """Water trimers from "train" or "validation". Every index is matched by its place in the file."""
    index = np.sort(np.asarray(list(trimers_in((name,))), dtype=np.int64))
    if count is not None:
        index = np.random.default_rng(0).choice(index, count, replace=False)
    trimers = load_water_geometries(index)
    return Water(
        index=torch.from_numpy(index),
        elements=torch.tensor([[NUMBER[e] for e in t.elements] for t in trimers]),
        positions=torch.from_numpy(np.stack([t.positions for t in trimers])).float(),
        molecule=torch.tensor([["ABC".index(str(m)) for m in t.molecule] for t in trimers]),
        energy=torch.from_numpy(np.asarray(load_qaqua().energies)[index]).float(),
    )


def predict(network, water, scale):
    with torch.no_grad():
        parts = [network(*water.pick(rows)[1:4]) for rows in torch.arange(len(water.index)).split(1000)]
    return torch.cat(parts) * scale


def rmse(error):
    return error.pow(2).mean().sqrt().item()


def train(network, water, scale, epochs, lr, batch, after_epoch):
    optimizer = torch.optim.AdamW(network.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    for epoch in range(1, epochs + 1):
        for rows in torch.randperm(len(water.index)).split(batch):
            part = water.pick(rows)
            guess = network(part.elements, part.positions, part.molecule)  # 1. guess
            loss = (guess - part.energy / scale).pow(2).mean()  # 2. how wrong?
            if not torch.isfinite(loss):
                raise SystemExit(f"The loss became {loss.item()} in epoch {epoch}")
            optimizer.zero_grad()
            loss.backward()  # 3. which way should each weight move?
            torch.nn.utils.clip_grad_norm_(network.parameters(), 10.0)
            optimizer.step()  # 4. move them a little
        scheduler.step()
        after_epoch(epoch)


def learn_ten():
    """A model that cannot memorize 10 trimers has a bug."""
    water = load("train", 10)
    scale = water.energy.std()
    torch.manual_seed(0)
    network = GraphNetwork()
    print(f"guessing zero: {rmse(water.energy):.4f} kcal/mol")
    print(f"before training: {rmse(predict(network, water, scale) - water.energy):.4f}")
    train(network, water, scale, 1000, 0.002, 10, lambda epoch: None)
    print(f"after training: {rmse(predict(network, water, scale) - water.energy):.4f}")


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def full_run(args):
    out = Path("results/own_model") / f"rounds{args.rounds}_lr{args.lr}_seed{args.seed}"
    if (out / "predictions.csv").exists():
        raise SystemExit(f"{out} already holds a finished run. Nothing was changed.")
    out.mkdir(parents=True, exist_ok=True)
    settings = vars(args) | {
        "batch": 128,
        "weights_used": "last epoch",
        "git_commit": git("rev-parse", "HEAD"),
        "uncommitted_changes": bool(git("status", "--porcelain", "--untracked-files=no")),
        "slurm_job": os.environ.get("SLURM_ARRAY_JOB_ID"),
        "slurm_task": os.environ.get("SLURM_ARRAY_TASK_ID"),
    }
    (out / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")

    water, validation = load("train"), load("validation")
    scale = water.energy.std()
    torch.manual_seed(args.seed)
    network = GraphNetwork(rounds=args.rounds)
    print(f"{len(water.index)} training and {len(validation.index)} validation trimers", flush=True)
    print(f"{sum(p.numel() for p in network.parameters())} weights", flush=True)
    print(f"guessing zero on validation: {rmse(validation.energy):.4f} kcal/mol", flush=True)

    start = time.time()
    with open(out / "log.csv", "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["epoch", "validation_rmse", "minutes"])

        def after_epoch(epoch):
            error = rmse(predict(network, validation, scale) - validation.energy)
            minutes = (time.time() - start) / 60
            writer.writerow([epoch, error, round(minutes, 2)])
            file.flush()
            if epoch <= 3 or epoch % 10 == 0:
                print(f"epoch {epoch:3d}   validation {error:.4f}   {minutes:.1f} min", flush=True)

        train(network, water, scale, args.epochs, args.lr, 128, after_epoch)

    torch.save({"weights": network.state_dict(), "scale": scale, "rounds": args.rounds}, out / "last.pt")
    print(f"training error: {rmse(predict(network, water, scale) - water.energy):.4f}")
    guess = predict(network, validation, scale)
    with open(out / "predictions.csv", "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["trimer_index", "reference", "own_model"])
        writer.writerows(zip(validation.index.tolist(), validation.energy.tolist(), guess.tolist()))
    print(f"finished: validation {rmse(guess - validation.energy):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ten", action="store_true", help="only check that it can learn 10 trimers")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 2)))
    if args.ten:
        learn_ten()
    else:
        full_run(args)
