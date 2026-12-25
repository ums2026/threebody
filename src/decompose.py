"""Split a trimer into the seven subsystems needed for a three-body analysis.

YOU WRITE THIS. It is the core of the project.

Given a trimer ABC, return: ABC, AB, AC, BC, A, B, C.

Notes before you start:
  - Decide how a molecule is identified (connectivity? explicit indices in the
    dataset?) and write that decision down here.
  - Subsystem geometries must be the trimer's geometries unchanged. Do not
    relax anything.
  - Return something that carries which subsystem it is, so results can be
    keyed by it.
"""


def subsystems(trimer):
    """Return the seven subsystems of a trimer, labelled."""
    raise NotImplementedError("Write this yourself.")
