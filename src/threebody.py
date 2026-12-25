"""The three-body energy from a set of subsystem energies.

YOU WRITE THIS.

    E_3 = E(ABC) - [E(AB) + E(AC) + E(BC)] + [E(A) + E(B) + E(C)]

The monomers are added back because subtracting the three dimers removes
each monomer twice. Be able to explain that sentence without reading it.
"""


def three_body_energy(energies):
    """Given a dict of subsystem label -> energy, return the three-body term."""
    raise NotImplementedError("Write this yourself.")
