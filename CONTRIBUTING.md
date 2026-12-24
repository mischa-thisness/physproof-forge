# Contributing

The most useful contribution is to break a claim: see [Refute me](https://github.com/mischa-thisness/PhysProof/blob/main/docs/REFUTE.md).

For a change to this repository:

1. **Read the rules.** [AGENTS.md](AGENTS.md) lists them, and they hold for people and for AI agents.
2. **Run the gates.** They need only Python:

   ```bash
   python -m unittest discover -s tests
   python -m guards.guard_mutation --repo . --workers 4
   python -m guards.spdx_audit --repo . --check-pyproject --check-source
   ```

   A new guard also needs a mutant in `guards/guard_mutation.py` that shows that its test can fail.
3. **Keep the documents true.** After a change to a figure or a shared text, run `python ../physproof-live/scripts/docs_gate.py write`, and then `check`. Figures come from [docs/facts.json](docs/facts.json), strong words need a row in [docs/CLAIMS.md](docs/CLAIMS.md), and texts between `shared:` marks are edited in `physproof-live/docs/shared/`.
4. **Say where code comes from.** The core has no dependencies, and `guards/spdx_audit.py` refuses copyleft code. Data sets are named in `docs/attributions/`.
5. **Name the authors.** If an AI model wrote part of the change, say so in the commit, for example with a `Co-Authored-By` line.

The code is under the [MIT licence](LICENSE). By contributing, you agree to that for your work.
