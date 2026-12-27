"""Check src/training_data.py on the full train and validation sets. Reports only.

Nothing is trained. Run on a compute node, from the project folder:
    srun --cpus-per-task=1 --mem=6G --time=00:15:00 \
        .venv/bin/python -m analysis.check_training_data
"""

import resource

import numpy as np

from analysis.mace_error import load_mace, load_reference
from src.training_data import SMALLEST_STD, descriptor_mean_std, load_set, raw_mean_std

for name in ("test", "far"):
    try:
        load_set(name)
    except ValueError as error:
        print(f"{name} refused: {error}")
    else:
        raise SystemExit(f"{name} was NOT refused")

# The error table's own loaders, as a second route to the same numbers.
table_mace, table_reference = load_mace(), load_reference()

for name in ("train", "validation"):
    data = load_set(name)
    print(f"\n{name}")
    for field, value in data._asdict().items():
        if field != "name":
            print(f"  {field:13s}{str(tuple(value.shape)):18s}{value.dtype}")
    signs = data.signs.numpy()
    print(f"  signs by row  {' '.join(f'{int(s):+d}' for s in signs)}")
    print(f"  signs         {(signs == 1).sum()} of +1, {(signs == -1).sum()} of -1")

    target = data.target.double().numpy()
    print(f"  target RMSE   {np.sqrt((target**2).mean()):.6f} kcal/mol")
    indices = data.trimer_index.tolist()
    print(f"  same trimers as the error table: {set(indices) == set(table_reference[name])}")
    other = np.array([table_reference[name][i] - table_mace[i] for i in indices])
    print(f"  largest target difference from the error table: "
          f"{np.abs(target - other).max():.1e} kcal/mol")
    print(f"  descriptors   {data.descriptors.nbytes / 1e9:.3f} GB in memory")

    few = load_set(name, limit=700)
    same = all(np.array_equal(getattr(few, f).numpy(), getattr(data, f)[:700].numpy())
               for f in ("descriptors", "target", "trimer_index"))
    print(f"  limit=700 equals the first 700 of the full set: {same}")

    if name == "train":
        mean, std = raw_mean_std(data)
        order = np.argsort(std.numpy())
        print(f"  raw std: smallest {std.min():.3e}, median {std.median():.3e}, "
              f"largest {std.max():.3e}")
        print("  ten smallest (descriptor: std, mean)")
        for i in order[:10]:
            print(f"    {i:3d}: {std[i]:.3e}  {mean[i]:+.3e}")
        print(f"  below {SMALLEST_STD:g}: {int((std < SMALLEST_STD).sum())}")
        used_mean, used_std = descriptor_mean_std(data)
        total, squares = np.zeros(256), np.zeros(256)
        largest = 0.0
        for part in data.descriptors.split(1000):
            z = ((part - used_mean) / used_std).double().numpy()
            total += z.sum((0, 1))
            squares += (z**2).sum((0, 1))
            largest = max(largest, np.abs(z).max())
        count = data.descriptors.shape[0] * 36
        print(f"  after scaling: largest |mean| {np.abs(total / count).max():.1e}, "
              f"std {np.sqrt(squares / count).min():.6f}-{np.sqrt(squares / count).max():.6f}, "
              f"largest |value| {largest:.1f}")
    else:
        try:
            raw_mean_std(data)
        except ValueError as error:
            print(f"  mean/std refused: {error}")
        else:
            raise SystemExit("mean/std accepted validation data")

peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
print(f"\npeak memory of this whole check {peak / 1e9:.2f} GB")
