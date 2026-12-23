# Contributing to undoket

undoket is an experiment and is not actively maintained. Bug reports and pull requests are
welcome, but they may stay unanswered. If you want to build on undoket, a fork is a good
choice: the license allows it.

## Development

You need [uv](https://docs.astral.sh/uv/) and Python 3.12, 3.13 or 3.14.

```bash
uv sync
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

[How undoket works](docs/how-it-works.md) is a tour of the compiler.

## Conventions

- Write the test first. A change of the language also needs its line in
  [docs/spec.md](docs/spec.md) and support in the reference interpreter,
  `tests/reference.py`.
- After a change of the compiler, run more random programs than the tests do: raise the
  number of seeds in `test_random_programs`. Rare errors showed up only after tens of
  thousands of programs.
- Pull requests are squash-merged, so title them as a
  [Conventional Commit](https://www.conventionalcommits.org), for example
  `fix(kickmix): free the carry of a comparison`.

## Releasing

Raise `version` in `pyproject.toml` in a pull request, and run `uv lock`. After the merge,
open Actions, pick the `release` workflow and run it on `main`. It runs the tests again,
publishes the package to PyPI through its trusted publisher, and creates the tag and the
GitHub release.

Versions stay below 1.0. While the first number is 0, semantic versioning promises no
stability, which is what this project can offer: raise the last number for a fix and the
middle one for a change of the language. The workflow refuses a version of 1.0 or more.
