"""The three-body energy from the energies of a trimer's seven pieces.

    E3 = E(ABC) - [E(AB) + E(AC) + E(BC)] + [E(A) + E(B) + E(C)]

Subtracting the three pairs removes each single molecule twice, but the trimer
contains each one only once, so the singles are added back. Negative means the
three-body effect makes the trimer more stable. Same definition as 3B-69.
"""


def three_body_energy(energies):
    """Return the three-body energy, in the same units as the input.

    energies: dict with keys "A", "B", "C", "AB", "AC", "BC", "ABC".
    """
    pairs = energies["AB"] + energies["AC"] + energies["BC"]
    singles = energies["A"] + energies["B"] + energies["C"]
    return energies["ABC"] - pairs + singles
