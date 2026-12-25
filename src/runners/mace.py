"""MACE runner. Thin wrapper only: no physics decisions in here."""


class MaceRunner:
    def __init__(self, checkpoint: str, device: str = "cpu"):
        self.checkpoint = checkpoint
        self.device = device
        self.name = "mace"
        self.version = checkpoint
        raise NotImplementedError("Load the calculator here.")

    def energy(self, atoms) -> float:
        raise NotImplementedError
