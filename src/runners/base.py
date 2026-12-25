"""Interface every model runner implements.

Keep this interface narrow. If adding a third model takes more than an
afternoon, the interface is wrong.
"""

from typing import Protocol


class Runner(Protocol):
    name: str
    version: str

    def energy(self, atoms) -> float:
        """Total energy of a structure, in the project's single unit."""
        ...
