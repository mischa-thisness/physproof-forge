# Security

## What to report privately

- A certificate that a guard in `guards/` lets through although it weakens a statement, hides an axiom or was never checked
- A way to make `nanoda_lib` or the checks in `guards/kernel_primitives.py` accept a false proof
- A path from this repository's output into a trusted file of `PhysProof` that skips the kernel
- A leaked secret or personal detail

Use **Report a vulnerability** on the [Security tab](https://github.com/mischa-thisness/physproof-forge/security). If that button is not there, open an issue that says only that you have a private report, without the details.

A bug in Lean itself or in `nanoda_lib` should also go to its own maintainers: [Lean 4](https://github.com/leanprover/lean4/security), [`nanoda_lib`](https://github.com/ammkrn/nanoda_lib).

## What to report in the open

A claim that is wrong or overstated is not a secret. Please use the [refutation page](https://github.com/mischa-thisness/PhysProof/blob/main/docs/REFUTE.md).

## Which version

Only the newest commit on `main` is maintained. Name the commit that you tested.
