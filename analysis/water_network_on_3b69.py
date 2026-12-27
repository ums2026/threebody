"""Test the water-trained correction networks on 3B-69. RMSE in kcal/mol.

Loads best.pt from the three runs with 128 hidden units and learning rate 0.0003
(seeds 0, 1 and 2), adds each network's correction to MACE, and compares with the
reference energies. Nothing is trained or chosen here. The networks have only
seen water.

"Seed average" is the average of the three RMSEs. The count of trimers that got
closer to the reference, and the lists of most improved and most worsened, use
the average of the three corrections instead.

Donor rule (decided by the author before the first run, see DECISIONS.md): a
trimer is a hydrogen bond donor if any H in it is bonded to O or N. Kinds are
counted as crystals: analysis/count_kinds.py found that no molecule is in two.

Run from the project folder:  .venv/bin/python -m analysis.water_network_on_3b69
"""

from pathlib import Path

import numpy as np
import torch

from src.decompose import is_bonded
from src.network import CorrectionNetwork
from src.run_3b69_mace import geometry_files, read_trimer
from src.training_data_3b69 import load_3b69

RUNS = Path(__file__).resolve().parents[1] / "results" / "sweep"
HIDDEN = 128
SEEDS = (0, 1, 2)


def load_network(seed):
    """Return the trained network, scaled with the mean and std it was trained with."""
    state = torch.load(RUNS / f"h{HIDDEN}_lr0.0003_seed{seed}" / "best.pt", weights_only=True)
    network = CorrectionNetwork(state["mean"], state["std"], HIDDEN)
    network.load_state_dict(state)
    return network.eval()


def is_donor(atoms):
    """True if any H is bonded to O or N, using the bond rule in src/decompose.py."""
    hydrogens = [i for i, s in enumerate(atoms.symbols) if s == "H"]
    others = [i for i, s in enumerate(atoms.symbols) if s in ("O", "N")]
    return any(is_bonded(atoms, h, x) for h in hydrogens for x in others)


def rmse(errors):
    return np.sqrt((errors**2).mean())


def print_groups(groups, data, reference, before, after, after_average):
    """RMSE of each group, then how many trimers got closer to the reference."""
    seeds = [f"seed {seed}" for seed in SEEDS]
    print("RMSE, kcal/mol (zero = always guessing zero)")
    print(f"{'':20s}{'trimers':>8s}{'kinds':>7s}{'zero':>9s}{'MACE':>9s}"
          + "".join(f"{s:>9s}" for s in seeds) + f"{'seed average':>14s}")
    for name, chosen in groups.items():
        scores = [rmse(errors[chosen]) for errors in after]
        print(f"{name:20s}{chosen.sum():8d}{len(set(data.crystal[chosen])):7d}"
              f"{rmse(reference[chosen]):9.4f}{rmse(before[chosen]):9.4f}"
              + "".join(f"{s:9.4f}" for s in scores) + f"{np.mean(scores):14.4f}")

    print("\nTrimers closer to the reference than MACE alone")
    print(f"{'':20s}{'trimers':>8s}" + "".join(f"{s:>9s}" for s in seeds)
          + f"{'average correction':>20s}")
    for name, chosen in groups.items():
        counts = [(np.abs(errors) < np.abs(before))[chosen].sum()
                  for errors in (*after, after_average)]
        print(f"{name:20s}{chosen.sum():8d}" + "".join(f"{c:9d}" for c in counts[:-1])
              + f"{counts[-1]:20d}")


def print_changes(data, donor, molecules, before, after):
    """The 10 most improved and 10 most worsened trimers, average correction."""
    change = np.abs(after) - np.abs(before)  # negative = closer to the reference
    order = np.argsort(change)
    for title, places in (("Improved most", order[:10]), ("Got worst", order[::-1][:10])):
        print(f"\n{title}, average of the three corrections, kcal/mol")
        print(f"{'id':5s}{'molecule':22s}{'group':8s}{'donor':7s}{'reference':>10s}{'MACE':>9s}"
              f"{'corrected':>11s}{'error before':>14s}{'error after':>13s}{'change in size':>16s}")
        for i in places:
            print(f"{data.trimer_id[i]:5s}{molecules[i]:22s}{data.group[i]:8s}"
                  f"{'yes' if donor[i] else 'no':7s}{data.reference[i]:10.3f}{data.mace[i]:9.3f}"
                  f"{data.reference[i] + after[i]:11.3f}{before[i]:+14.3f}{after[i]:+13.3f}"
                  f"{change[i]:+16.3f}")


def main():
    data = load_3b69()
    mace, reference = data.mace.numpy(), data.reference.numpy()
    with torch.no_grad():
        corrections = [load_network(seed)(data.descriptors, data.signs).double().numpy()
                       for seed in SEEDS]
    before = mace - reference
    after = [mace + correction - reference for correction in corrections]
    after_average = mace + np.mean(corrections, axis=0) - reference

    files = geometry_files()
    donor = np.array([is_donor(read_trimer(files[i])) for i in data.trimer_id.tolist()])
    molecules = [files[i].stem[4:] for i in data.trimer_id.tolist()]
    water = data.crystal == "01"
    groups = {"water": water, "non-water": ~water}
    groups |= {f"{g}, non-water": (data.group == g) & ~water for g in ("Low", "Medium", "High")}
    groups |= {"donor, non-water": donor & ~water, "non-donor": ~donor & ~water}

    print("Medium MACE-OFF23 plus the water-trained correction, on 3B-69\n")
    print_groups(groups, data, reference, before, after, after_average)
    print_changes(data, donor, molecules, before, after_average)
    for name in ("donor, non-water", "non-donor"):
        kinds = {c: molecules[list(data.crystal).index(c)] for c in data.crystal[groups[name]]}
        print(f"\n{name}: " + ", ".join(f"{c} {m}" for c, m in kinds.items()))


if __name__ == "__main__":
    main()
