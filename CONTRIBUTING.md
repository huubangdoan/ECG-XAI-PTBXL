# Contributing

This guide sets the branch model, the commit format and the coding rules for this repository. Read [README.md](README.md) for the pipeline and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the stage contracts.

## Branch model

```mermaid
gitGraph
    commit id: "initial"
    branch develop
    checkout develop
    commit id: "base"
    branch "fix/example"
    checkout "fix/example"
    commit id: "fix with test"
    checkout develop
    merge "fix/example"
```

- `main` is protected. Do not push to it directly.
- `develop` is the base branch for all work.
- Create a branch from `develop` with one of these prefixes:
  - `feat/<topic>` for a new feature or stage.
  - `fix/<topic>` for a bug fix.
  - `docs/<topic>` for documentation only.
- Open the pull request into `develop`. CI must pass before the merge.
- Keep one topic per branch. Use short lowercase topics with hyphens, for example `feat/occlusion-report`.

The branch model is decision D6 in [docs/DATA_DECISIONS.md](docs/DATA_DECISIONS.md).

## Commit messages

Use Conventional Commits: `<type>: <summary>`. Write the summary in the imperative mood and keep it under about 72 characters.

| Type | Use |
| --- | --- |
| `feat` | New behavior |
| `fix` | Bug fix |
| `docs` | Documentation only |
| `test` | Tests only |
| `refactor` | Code change with no behavior change |
| `chore` | Build, CI or tooling |

Examples:

- `feat: add per-class thresholds to stage 06`
- `fix: reject a stale attribution index in stage 08`
- `docs: describe the run directory layout`

## Pull request checklist

Check every item before you ask for a review:

- [ ] `ruff check .` passes.
- [ ] `python -m pytest -q` passes.
- [ ] The pull request commits no data and no artifacts: nothing from `data/raw/`, `data/processed/`, `data/interim/` or `artifacts/`, and no `.npy`, `.pt`, `.dat` or `.hea` files.
- [ ] Docs are updated in the same pull request as the code: `README.md`, `docs/ARCHITECTURE.md` and, for a data change, `docs/DATA_DECISIONS.md`.
- [ ] No notebook in the pull request has outputs larger than 5 MB.

## Coding standards

- **Source layout.** Package code lives in `src/ecgxai/`. Each script in `scripts/` only calls a `main()` function from the package; argument parsing lives in the package.
- **Type hints and docstrings.** Every function in `src/ecgxai/` has type hints and a docstring. A docstring that describes an array states its shape and dtype, for example `(N, 12, 1000)` `float32`.
- **Tests first for logic.** Write the test that defines the behavior, see it fail, then write the code. Reproduce a bug with a failing test before you fix it. Tests must run offline with synthetic data; see `tests/conftest.py`.
- **Config-driven values.** Read paths, sampling rate, folds, seeds and hyperparameters from `configs/data.yaml`, `configs/train.yaml` or `configs/explain.yaml`. Do not hard-code them in logic.
- **No hard-coded class or lead lists.** Import `SUPERCLASSES` and `LEADS` from `ecgxai.config`. Do not write the class or lead names again in code.
- **Seeds.** Call `set_seed()` from `ecgxai.utils.seed` before training or any shuffle.
- **Atomic outputs.** Write artifacts with the helpers in `ecgxai.io_utils` (`atomic_write_json()`, `atomic_write_csv()`, `atomic_write_bytes()`).
- **Run paths.** Get every stage 05-09 path from `ecgxai.artifacts.RunPaths`. Do not build run paths by hand.
- **Style.** Follow the ruff settings in `pyproject.toml`. Use snake case for functions and variables, Pascal case for classes and upper snake case for constants. Use lowercase ASCII file names without spaces.

## Data rules

- Never commit data. `.gitignore` excludes `data/raw/`, `data/processed/`, `data/interim/`, `artifacts/` and binary array and checkpoint files.
- Never tune on test. Select thresholds, hyperparameters and checkpoints on val. Use test only for the final report.
- Fit every statistic (normalization, imputation, thresholds) on the split that the contract names: train for normalization, val for thresholds.
- Do not change a processed dataset in place. A changed data decision gets a new decision record and a new `ptbxl_100hz_vN` directory. See "How to change a contract" in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). `--force` rebuilds the current version in place. Use it only to repair a build with unchanged decisions.

## Notebook rules

- Name notebooks `notebooks/<NN>_<topic>.ipynb` with a two-digit number, for example `notebooks/01_metadata_eda.ipynb`.
- Write notebooks in English.
- Import logic from `ecgxai`. Do not copy label mapping, filtering, normalization or model code into a notebook.
- Before you commit, restart the kernel and run all cells. Remove long printed logs.
- Put findings in [docs/eda/EDA_FINDINGS.md](docs/eda/EDA_FINDINGS.md) and the planned analysis tasks in [docs/ROADMAP.md](docs/ROADMAP.md).
