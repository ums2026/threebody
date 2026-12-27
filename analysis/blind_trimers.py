from src.training_data import load_set


def report(data):
    blind = data.mace.abs() < 1e-6
    missed = (data.reference - data.mace)[blind]
    leftover = ((missed ** 2).sum() / len(blind)).sqrt().item()
    print(f"{data.name}: {int(blind.sum())} of {len(blind)} are blind")
    print(f"leftover error: {leftover:.5f} kcal/mol")


tiny = load_set("train", limit=10)
for mace, target in zip(tiny.mace.tolist(), tiny.target.tolist()):
    print(f"MACE {mace:10.6f}   target {target:10.6f}")

report(tiny)
report(load_set("validation"))
