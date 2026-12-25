"""The most important test in the project.

A strictly pairwise-additive potential has, by construction, zero three-body
energy. If your decomposition says otherwise, the plumbing is broken and every
later result is a bug you will mistake for physics.

YOU WRITE THE ASSERTION.
"""

import pytest


@pytest.mark.skip(reason="write me first")
def test_pairwise_potential_gives_zero_three_body():
    # Build a trimer. Compute its subsystem energies with a plain
    # Lennard-Jones potential. Assert the three-body term is zero to
    # machine precision.
    raise NotImplementedError
