"""Count the kinds of molecules in 3B-69. Geometry only: no energies, no split.

Rule (decided by the author): trimers that share any molecule are the same kind,
including through a chain of shared molecules.

Two molecules are the same if their atoms can be matched so that every element
and every bond agrees. Bonds come from is_bonded in src/decompose.py. This does
not see cis/trans or mirror-image differences, so the one molecule here where
cis/trans matters (maleic acid) has its angle printed.

Run from the project folder:
    python -m analysis.count_kinds
"""

from pathlib import Path

import networkx as nx
from ase import Atoms
from networkx.algorithms.isomorphism import GraphMatcher, categorical_node_match

from src.decompose import find_molecules, is_bonded

GEOMETRIES = Path("data/3b69/geometries")

# Read from atomic_numbers in the small and medium MACE-OFF23 checkpoints.
MACE_OFF23_ELEMENTS = {"H", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I"}

# Typed in from chemistry, not from the file names. Each entry lists the
# non-hydrogen atoms with their hydrogens, then the bonds between them.
NAMES = {
    "water": ("OH2", ""),
    "formaldehyde": ("CH2 O", "0-1"),
    "methanol": ("CH3 OH", "0-1"),
    "ethyne": ("CH CH", "0-1"),
    "acetonitrile": ("CH3 C N", "0-1 1-2"),
    "nitromethane": ("CH3 N O O", "0-1 1-2 1-3"),
    "acetic acid": ("CH3 C O OH", "0-1 1-2 1-3"),
    "oxalic acid": ("C O OH C O OH", "0-1 0-2 0-3 3-4 3-5"),
    "vinylene carbonate": ("O C O CH CH O", "0-1 1-2 2-3 3-4 4-0 1-5"),
    "acetamide": ("CH3 C O NH2", "0-1 1-2 1-3"),
    "imidazole": ("NH CH N CH CH", "0-1 1-2 2-3 3-4 4-0"),
    "3-hydroxyisoxazole": ("O N C CH CH OH", "0-1 1-2 2-3 3-4 4-0 2-5"),
    "pyrazole": ("NH N CH CH CH", "0-1 1-2 2-3 3-4 4-0"),
    "1,3,5-triazine": ("N CH N CH N CH", "0-1 1-2 2-3 3-4 4-5 5-0"),
    "2-cyanoacetamide": ("N C CH2 C O NH2", "0-1 1-2 2-3 3-4 3-5"),
    "cyanoguanidine": ("N C N C NH2 NH2", "0-1 1-2 2-3 3-4 3-5"),
    "1,2,4-triazolidine-3,5-dione (urazole)": (
        "NH NH C NH C O O", "0-1 1-2 2-3 3-4 4-0 2-5 4-6"),
    "2-oxazolidinone": ("O C NH CH2 CH2 O", "0-1 1-2 2-3 3-4 4-0 1-5"),
    "succinic anhydride": ("O C CH2 CH2 C O O", "0-1 1-2 2-3 3-4 4-0 1-5 4-6"),
    "benzene": ("CH CH CH CH CH CH", "0-1 1-2 2-3 3-4 4-5 5-0"),
    "maleic acid": ("C CH CH C O OH O OH", "0-1 1-2 2-3 0-4 0-5 3-6 3-7"),
    "p-benzoquinone": ("C CH CH C CH CH O O", "0-1 1-2 2-3 3-4 4-5 5-0 0-6 3-7"),
    "uracil": ("NH C NH C CH CH O O", "0-1 1-2 2-3 3-4 4-5 5-0 1-6 3-7"),
    "3,4-cyclobutylfuran": ("O CH C C CH CH2 CH2", "0-1 1-2 2-3 3-4 4-0 2-5 5-6 6-3"),
}

# Total bond order -> formal charge, for each element handled. Carbon must have
# four bonds, so a carbon ion or radical is reported as "no structure found".
CHARGES = {"H": {1: 0}, "C": {4: 0}, "N": {2: -1, 3: 0, 4: 1}, "O": {1: -1, 2: 0, 3: 1}}


def read_geometry(path):
    """Read one xyz file. Line 2, the comment, is dropped in case it has an energy."""
    lines = path.read_text().splitlines()
    rows = [line.split() for line in lines[2:2 + int(lines[0])]]
    return Atoms([r[0] for r in rows], positions=[[float(x) for x in r[1:4]] for r in rows])


def bond_graph(atoms, molecule):
    """Graph of one molecule: a node per atom, an edge per bond."""
    graph = nx.Graph()
    for i in molecule:
        graph.add_node(i, element=atoms.symbols[i])
    graph.add_edges_from((i, j) for i in molecule for j in molecule
                         if i < j and is_bonded(atoms, i, j))
    return graph


def named_graph(atom_list, bonds):
    """Build the same kind of graph from an entry in NAMES."""
    graph = nx.Graph()
    for i, label in enumerate(atom_list.split()):
        element, _, count = label.partition("H")
        graph.add_node(i, element=element)
        for h in range(int(count or 1) if "H" in label else 0):
            graph.add_node((i, h), element="H")
            graph.add_edge(i, (i, h))
    graph.add_edges_from(tuple(map(int, bond.split("-"))) for bond in bonds.split())
    return graph


def matcher(first, second):
    return GraphMatcher(first, second, node_match=categorical_node_match("element", None))


def formula(graph):
    symbols = [element for _, element in graph.nodes(data="element")]
    return Atoms(symbols).get_chemical_formula(mode="hill")


def net_charges(graph):
    """Net charge of the best Lewis structure: fewest charged atoms, then most bonding.

    The second rule is an assumption. It matters only for nitromethane, where it
    picks the usual N+ and O- over an uncharged N with two O-.

    Tries every single/double/triple bond pattern. Returns (net charges, number
    of charged atoms), or (None, None) if no pattern works.
    """
    bonds = list(graph.edges)
    left = dict(graph.degree)       # bonds of each atom not yet given an order
    total = dict.fromkeys(graph, 0)  # bond order given to each atom so far
    allowed = {i: CHARGES.get(graph.nodes[i]["element"], {}) for i in graph}
    found = {}

    def fill(k):
        if k == len(bonds):
            charges = [allowed[i][total[i]] for i in graph]
            rank = (sum(c != 0 for c in charges), -sum(total.values()))
            found.setdefault(rank, set()).add(sum(charges))
            return
        for order in (1, 2, 3):
            for i in bonds[k]:
                total[i] += order
                left[i] -= 1
            # Keep going only if both atoms can still reach an allowed total.
            if all(any(t == total[i] if left[i] == 0 else t >= total[i] + left[i]
                       for t in allowed[i]) for i in bonds[k]):
                fill(k + 1)
            for i in bonds[k]:
                total[i] -= order
                left[i] += 1

    fill(0)
    return (sorted(found[min(found)]), min(found)[0]) if found else (None, None)


def main():
    files = sorted(GEOMETRIES.glob("*.xyz"))
    trimers = {path.stem[:3]: read_geometry(path) for path in files}
    assert len(files) == len(trimers) == 69, "expected 69 trimers"

    references = {name: named_graph(*entry) for name, entry in NAMES.items()}
    kinds = []            # one dictionary per distinct molecule
    contents = {}         # trimer -> its three molecules, as places in kinds
    for trimer, atoms in trimers.items():
        molecules = find_molecules(atoms)
        assert len(molecules) == 3, f"{trimer}: {len(molecules)} molecules"
        contents[trimer] = []
        for molecule in molecules:
            graph = bond_graph(atoms, molecule)
            for place, kind in enumerate(kinds):
                if matcher(kind["graph"], graph).is_isomorphic():
                    break
            else:
                place = len(kinds)
                names = [n for n, g in references.items() if matcher(g, graph).is_isomorphic()]
                assert len(names) <= 1, f"two names for one molecule: {names}"
                kinds.append({"graph": graph, "name": names[0] if names else "NAME NOT KNOWN",
                              "copies": []})
            kinds[place]["copies"].append((trimer, graph))
            contents[trimer].append(place)

    def label(place):
        return f"{kinds[place]['name']} [{formula(kinds[place]['graph'])}]"

    def trimers_with(place):
        return sorted({trimer for trimer, _ in kinds[place]["copies"]})

    def crystals(names):
        return sorted({name[:2] for name in names})

    print(f"{len(trimers)} trimers, {len(crystals(trimers))} crystals, "
          f"{sum(map(len, contents.values()))} molecules")

    print(f"\n1. Distinct molecules: {len(kinds)}")
    for place in range(len(kinds)):
        found = trimers_with(place)
        print(f"  {label(place):52s} crystals {' '.join(crystals(found))}  "
              f"trimers {' '.join(found)}  ({len(kinds[place]['copies'])} copies)")
    formulas = [formula(kind["graph"]) for kind in kinds]
    for shared in sorted({f for f in formulas if formulas.count(f) > 1}):
        print(f"  same formula, different structure: {shared}: "
              + ", ".join(k["name"] for k, f in zip(kinds, formulas) if f == shared))
    for kind in kinds:
        if kind["name"] == "maleic acid":
            angles = []
            for trimer, graph in kind["copies"]:
                match = next(matcher(references["maleic acid"], graph).isomorphisms_iter())
                angle = trimers[trimer].get_dihedral(*[match[i] for i in range(4)])
                angles.append(min(angle, 360 - angle))
            print(f"  maleic acid C-C=C-C angle, {len(angles)} copies: {min(angles):.1f} to "
                  f"{max(angles):.1f} degrees (0 = cis, maleic; 180 = trans, fumaric)")

    # Link each trimer to its molecules. Connected pieces are the groups.
    links = nx.Graph((("trimer", t), ("molecule", p)) for t, ps in contents.items() for p in ps)
    groups = sorted(sorted(name for side, name in piece if side == "trimer")
                    for piece in nx.connected_components(links))
    print(f"\n2. Groups under the shared-molecule rule: {len(groups)}")
    for number, group in enumerate(groups, 1):
        inside = sorted({place for trimer in group for place in contents[trimer]})
        print(f"  {number:2d}. crystals {' '.join(crystals(group))}  trimers {' '.join(group)}  "
              + " + ".join(label(place) for place in inside))
    mixed = [t for t, places in contents.items() if len(set(places)) > 1]
    print(f"  trimers holding more than one molecule type: {' '.join(mixed) or 'none'}")

    several = [p for p in range(len(kinds)) if len(crystals(trimers_with(p))) > 1]
    print(f"\n3. Molecules in more than one crystal: {len(several)}")
    for place in several:
        print(f"  {label(place)}: crystals {' '.join(crystals(trimers_with(place)))}")

    water = [p for p, kind in enumerate(kinds) if kind["name"] == "water"]
    wet = [t for t, places in contents.items() if set(places) & set(water)]
    print(f"\n4. Trimers containing water: {len(wet)}: {' '.join(wet)}")

    print("\n5. Charge and elements")
    print("  Net charge is worked out from the bonds. The xyz atoms do not state one.")
    unusual = 0
    for place, kind in enumerate(kinds):
        net, charged_atoms = net_charges(kind["graph"])
        if net != [0] or charged_atoms:
            unusual += 1
            print(f"  {label(place)}: net charge {net}, atoms with a formal charge {charged_atoms}")
    print(f"  other molecules, neutral with no charged atoms: {len(kinds) - unusual}")
    elements = {symbol for atoms in trimers.values() for symbol in atoms.symbols}
    print(f"  elements present: {' '.join(sorted(elements))}")
    print(f"  not supported by MACE-OFF23: "
          f"{' '.join(sorted(elements - MACE_OFF23_ELEMENTS)) or 'none'}")


if __name__ == "__main__":
    main()
