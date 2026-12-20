# Contributing to kana

Thank you for considering a contribution! This document covers the development
workflow, coding standards, and review process.

## Development Setup

```bash
# Clone the repository
git clone https://github.com/MacCracken/kana.git
cd kana

# The toolchain is pinned in cyrius.cyml; `cyrius version` must say the same
cyrius deps

# The truth gate's corpus, once: Python 3 and libmpfr, some three minutes
python3 -I -B scripts/oracle/gen.py --corpus .

# Everything that CI runs: needs qemu-aarch64, wine and rsync
bash scripts/gates.sh
```

## Pull Request Process

1. **Fork and branch** — create a feature branch from `main`.
2. **Keep commits focused** — one logical change per commit.
3. **Write tests** — new features require tests; bug fixes require a regression
   test.
4. **Run CI locally** before pushing:
   ```bash
   bash scripts/gates.sh
   ```
5. **Open a PR** against `main` with a clear description of the change.
6. **Address review feedback** — maintainers may request changes before merging.

## Code Style

- `cyrius fmt`, with `cyrius lint` and `cyrius doc --check` silent: every function has a comment that says what it gives.
- The rules for Cyrius code are in [CLAUDE.md](CLAUDE.md), and why things are as they are in [`docs/adr/`](docs/adr/).
- Physics functions say their units and conventions in their comments.

## Testing Requirements

- A change of the public API has tests, and a bug fix a test that fails without it: [the testing guide](docs/guides/testing.md).
- A numeric function has its exact value in `scripts/oracle/gen.py`. An expected value is never what a run printed.
- Benches are in `tests/*.bcyr`, and are run before and after a change that is for speed, alone: `bash scripts/bench-history.sh`.
- `cyrius distlib --all` after a change in `src/`: the bundles in `dist/` are committed.

## Commit Messages

Use clear, imperative-mood commit messages:

```
add Schmidt decomposition for bipartite states

fix NaN handling in von Neumann entropy edge case
```

## License

By contributing, you agree that your contributions will be licensed under the
same license as the project (see [LICENSE](LICENSE)).
