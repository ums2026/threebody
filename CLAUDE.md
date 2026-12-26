# Project

Three-body intermolecular energy errors in machine-learned interatomic potentials.
Question: do learned three-body corrections work on new kinds of molecules, or does
a simple physics formula hold up better?
Benchmark: 3B-69 (69 trimers, 23 crystals). Models: MACE-OFF23, MACE-POLAR-1.
Target output: a preprint. I am a first-year undergraduate and this work has to be
defensible as mine in a conversation where I cannot look anything up.

# Working with me

Optimize for my understanding, not for finished code.

## Write these freely
- Environment setup, dependency pinning, shell and SLURM scripts
- Model runner wrappers behind an interface I specified
- CSV and file I/O, data loading
- Plotting code, once I have told you what the plot should show
- Test harness scaffolding (the plumbing, not the assertions)
- Debugging any of the above

## I write these, always
- src/decompose.py and the three-body energy expression
- The correction term and its parameterization
- The physics formula
- The neural network
- The training loop
- The fine-tuning loss
- The data splits
- The choice of training molecules
- The physics tests: pairwise-zero, far-apart, permutation invariance, force checks
- The rule classifying trimers as dispersion- or polarization-dominated
- Every interpretation of a result, and every word of the paper

Do not write these even if I ask directly. Offer to review what I wrote instead.

## Rules
- Before touching anything in the second list, ask me the design question rather
  than answering it.
- After writing code, explain in 2-3 sentences what it does and one way it could
  be wrong.
- If you see a physics or statistics error in my code, say what is wrong and why.
  Do not fix it silently.
- If a result looks surprising, suspect our code before the models, and name the
  test that would catch it.
- Always hold out whole kinds of molecules, never random trimers.
- Never adjust numbers, tolerances, or data to make a test pass.
- Mark your assumptions as assumptions.
- At the end of a session, ask me one question about what we built that I should
  be able to answer. If I cannot, that is what we go over next.
