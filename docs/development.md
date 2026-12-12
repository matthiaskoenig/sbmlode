# Development

Contributions are welcome. The repository is [matthiaskoenig/sbmlode](https://github.com/matthiaskoenig/sbmlode); development happens against the `develop` branch via pull requests.

## Branch model

Two branches are permanent:

- **`develop`** is the default branch and the branch everything is integrated into. The documentation on [matthiaskoenig.github.io/sbmlode](https://matthiaskoenig.github.io/sbmlode) is published from it.
- **`main`** tracks the latest published release. It is fast-forwarded to the released commit by the `sync-main` job of the `CI-CD` workflow after the package went to PyPI, so `main` and the newest version on PyPI always agree. Nothing is developed on `main` and nothing is merged into it by hand.

Work happens on short lived branches off `develop`, which GitHub deletes after the merge. Releases are tagged on `develop`, see [Release](#release).

## Pull requests

Neither branch accepts a direct push, every change goes through a pull request against `develop`. This includes the maintainer, there is no bypass. A pull request can only be merged once the required checks are green:

| check | workflow | content |
| --- | --- | --- |
| `tests` | `ci-cd.yml` | the test matrix, python 3.15 on linux (a push to `develop`: on linux, macos and windows) |
| `R` | `ci-cd.yml` | the generated R code, run with Rscript and deSolve |
| `latex` | `ci-cd.yml` | the typst and LaTeX documents, compiled with typst and tectonic |
| `ruff` | `ruff.yml` | `ruff check` and `ruff format --check` |
| `ty` | `ty.yml` | `tox r -e ty` |
| `docs` | `docs.yml` | the release notes check and the strict zensical build including the API reference |

`tests` aggregates the test matrix into a single job, so the name of the required check stays the same when the matrix changes. A pull request tests on linux only, so that its checks are back within three minutes; a push to `develop` and a run on demand test on linux, macos and windows, and a release waits for that run, see [Release](#release), so a change which breaks macos or windows is found before it is released. The job `julia` runs the generated julia code; its packages take long to install and precompile, so it runs for every push to `develop` and on demand (`workflow_dispatch`), not for a pull request: it is no required check of a pull request, but a release waits for it as well.

Continuous integration is kept small and fast: a newer commit of a pull request cancels its running build, while a push to `develop` is never cancelled, so that every commit of `develop` has a complete run a release can rely on. uv caches the packages and the interpreters, julia its packages and tectonic its TeX packages; only the runs of `develop` save a cache, a pull request restores the one of `develop`. The julia packages are compiled for any x86-64 processor (`JULIA_CPU_TARGET=generic`): the runners differ in their processors, and a package compiled for another processor is compiled again, which took most runs of `julia` six minutes and more. The tests run in parallel on the cores of the runner (pytest-xdist), those of julia as well. The test matrix leaves julia and R to their jobs (`SBMLODE_JULIA` and `SBMLODE_RSCRIPT` name no command, so their tests skip at once), and the diffrax code of the curated cases of the SBML test suite (`test_diffrax_curated`) runs on linux only: the generated code is the same on every platform, the numbers of the engine on macos and windows are held to roadrunner by `tests/test_ode_diffrax.py`, and the sweep took a fifth of the time of the job on macos and windows. Dependabot proposes its updates once a month, and the matrix tests only the newest python. The other python versions and `lowest` are tested locally with `tox run`, see [Testing](#testing), before a pull request is opened.

Further rules: conversations have to be resolved before the merge, an approval is dismissed when new commits are pushed, the history stays linear (squash or rebase, no merge commits), and the maintainer is the code owner (`.github/CODEOWNERS`).

### Repository policies { #repository-policies }

The protection is implemented with [repository rulesets](https://docs.github.com/repositories/configuring-branches-and-merges-in-your-repository/managing-rulesets/about-rulesets) in `.github/rulesets/`, so a change to a policy is reviewed like any other change:

| ruleset | applies to | rules |
| --- | --- | --- |
| `develop.json` | `develop` | pull request required, the checks above, resolved conversations, linear history, no force push, no deletion, no bypass |
| `main.json` | `main` | linear history, no force push, no deletion, no bypass; the fast-forward of the release workflow needs none |
| `tags.json` | all tags | a tag cannot be deleted or moved |
| `tag-creation.json` | all tags | only a repository admin can create a tag, every tag is a release to PyPI |

Changing a policy means changing the json and applying it with `.github/rulesets/apply.sh`, which is idempotent and also sets the merge settings of the repository (auto-merge, delete branch on merge, squash and rebase only). It needs the [github cli](https://cli.github.com) authenticated as an admin of the repository.

## Setup

Development needs [uv](https://docs.astral.sh/uv/) and a checkout of the repository:

```bash
git clone https://github.com/matthiaskoenig/sbmlode.git
cd sbmlode
uv sync --extra dev
uv run pre-commit install
```

The environment is resolved from the committed `uv.lock`; after a change of a dependency in `pyproject.toml` run `uv lock`, the `documentation` workflow syncs with `uv sync --locked`. The tox environments resolve from `pyproject.toml`, whose lower bounds the `lowest` environment verifies. The `dev` extra holds everything used below.

## Testing

```bash
uv run pytest -m "not sbml_testsuite"         # the suite without the sweep over the SBML test suite
uv run pytest -m sbml_testsuite               # the sweep, every case of the SBML test suite
tox r -e py3.15                               # one python version, as continuous integration runs it
tox r -e py3.15 -- tests/test_ode_system.py   # one module in it
tox r -e lowest                               # the lowest versions of the dependencies on python 3.12
tox run                                       # every environment of `envlist` in turn: ty, lowest, py3.12 to py3.15
```

`tox run` is the complete test and is run before a pull request is opened: continuous integration runs only `py3.15`, on linux for a pull request and on linux, macos and windows for a push to `develop`, and `lowest` and the other python versions only run locally. It needs the interpreters, which uv installs with `uv python install 3.12 3.13 3.14 3.15`. The environments run one after the other, each on every core: `tox run-parallel` would start the workers of all five test environments at once, five processes of JAX per core, which exhausts the memory (on 20 cores and 62 GB, shared with other jobs, the kernel killed workers 179 times, tests which measure time failed and the run took 1 h 43 min; `tox run` passed on the same machine with no worker lost).

The tox environments run the tests in parallel on every core (pytest-xdist, `-n auto --dist loadgroup`), `uv run pytest -n auto --dist loadgroup` does the same in the development environment. The tests which share the julia or R process of a module run on one worker (`tests/conftest.py`), so that every worker does not start that process again. A test which takes half a minute or longer, the reverse mode of `DirectAdjoint` whose compilation by JAX takes that long, is marked `slow`: it runs locally, continuous integration deselects it with `-m "not sbml_testsuite and not slow"` and lists the 15 slowest tests (`--durations=15`), so that a test which becomes slow is seen.

The tests download the semantic cases of the [SBML test suite](https://github.com/sbmlteam/sbml-test-suite) 3.4.0 once into the cache directory (`$XDG_CACHE_HOME/sbmlode`, else `~/.cache/sbmlode`); `SBMLODE_TESTSUITE` names a directory which holds `semantic/` instead. Offline and without it, the tests which read a case skip. The golden documents of `tests/golden/` are written again with `SBMLODE_UPDATE_GOLDEN=1`.

On Linux the tests run with the standalone interpreters of uv (`UV_PYTHON_PREFERENCE=only-managed`); the extension of libroadrunner links against `libpython3.X.so.1.0`, which these interpreters ship in their `lib` directory, so the workflow puts that directory on `LD_LIBRARY_PATH`. libroadrunner 2.11.0 supplies wheels for python 3.15 on linux, macos and windows, so the numerical reference tests run on every supported python version.

### Toolchains

The julia and R code and the typst and LaTeX documents are run and compiled by the tests. Typst comes with the `typst` python package of the `test` extra. Julia, R and tectonic are no python packages: their tests skip when the toolchain is missing, and three tox environments, pinned to python 3.14 and not part of `envlist`, run them with `SBMLODE_REQUIRE_TOOLCHAINS=1`, which turns a missing toolchain into a failure:

```bash
tox r -e julia    # the generated julia code, julia with the packages of tests/julia/Project.toml
tox r -e R        # the generated R code, Rscript with the package deSolve
tox r -e latex    # the typst and LaTeX documents, tectonic on the path
```

Julia and R are called through the command prefixes in `SBMLODE_JULIA` (default `julia`) and `SBMLODE_RSCRIPT` (default `Rscript`), which can be a docker run instead of a local installation:

```bash
# julia: the packages, once, into the depot ~/.julia-docker
mkdir -p ~/.julia-docker/environments/sbmlode
cp tests/julia/Project.toml ~/.julia-docker/environments/sbmlode/
docker run --rm -v $HOME/.julia-docker:/root/.julia julia:1.11 \
    julia --project=@sbmlode -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'
export SBMLODE_JULIA="docker run --rm -v /tmp:/tmp -v $HOME/.julia-docker:/root/.julia -e JULIA_LOAD_PATH=@:@stdlib julia:1.11 julia --project=@sbmlode"

# R: the image with deSolve, once
docker build -t sbmlode-r -f tests/docker/r.Dockerfile tests/docker
export SBMLODE_RSCRIPT="docker run --rm -v /tmp:/tmp sbmlode-r Rscript"
```

`scripts/ode_report.py` runs the export over the whole SBML test suite, every case in a process of its own, and prints the pass rates of the [Verification](formats.md#verification):

```bash
uv run python scripts/ode_report.py
uv run python scripts/ode_report.py --format diffrax --format julia --format r
```

## Linting, formatting and type checking

```bash
uv run ruff check
uv run ruff format
uv run ty check
```

Warnings of ty are errors. Suppress an unavoidable diagnostic with a rule specific `# ty: ignore[rule-name]`. libsbml has no type stubs and creates its objects through SWIG: annotate the libsbml objects and use the explicit getters (`getId()`).

## Documentation

The documentation is built with [Zensical](https://zensical.org/) from `docs/`, configured in `zensical.toml`, and published from `develop` by the `documentation` workflow.

```bash
uv run python -m scripts.docs_images docs/images/ode   # the output of the export the guide shows
uv run python -m scripts.releasenotes                  # docs/release-notes.md from release-notes/
uv run zensical serve                                  # the preview
uv run zensical build --clean --strict                 # the build, a broken link fails
```

`docs/images/ode/` holds the output of the export of the repressilator, which the guide includes; the text files are committed and `tests/test_ode_docs.py` fails when they are no longer the output of the export. The SVG pages of the typst document are compiled by the workflow and are not committed. Math is typeset by MathJax, which is vendored in `docs/javascripts/mathjax/`. The API reference is rendered from the docstrings by mkdocstrings.

## Release

A release is made from `develop`:

1. branch off `develop`: `git switch -c release/x.y.z develop`
2. write the release notes in `release-notes/x.y.z.md`, the title and the logo as in the notes of the earlier releases; they are the body of the GitHub release and a section of the release notes page
3. bump the version: `uv run bump-my-version bump [major|minor|patch]`, which updates `src/sbmlode/__init__.py` and `CITATION.cff`, regenerates `docs/release-notes.md` and commits, without a tag
4. push the branch, open the pull request against `develop` and merge it once the checks are green
5. tag the merged commit on `develop` and push the tag:

    ```bash
    git switch develop && git pull
    git tag x.y.z
    git push origin x.y.z
    ```

    This starts the `CI-CD` workflow. A release does not run the tests again: the push of the merged commit to `develop` ran the test matrix, `R`, `latex` and `julia` on exactly this tree, and the job `tested on develop` waits for that run and fails unless it succeeded (or if there is none, or the tag is not on `develop`), so the tag can be pushed right after the merge; that run takes about five minutes (the test matrix on linux, macos and windows and `julia`), the checks of the pull request before it about three. Then the workflow builds the distributions (`build`), publishes them to [PyPI](https://pypi.org/project/sbmlode/) by trusted publishing (`publish`), creates the GitHub release (`github-release`) and fast-forwards `main` (`sync-main`). A tag cannot be moved or deleted afterwards. If the run on `develop` failed, fix it through a pull request, tag that commit instead, or re-run the failed jobs of the `develop` run and then of the release.

    The path of a release up to the upload can be tried without a tag: run the `CI-CD` workflow on `develop` by hand with `dry_run` (`gh workflow run ci-cd.yml --ref develop -f dry_run=true`), which runs `tested on develop` and `build` for the newest commit of `develop` and checks the release notes of the version of the package, and publishes nothing.

6. once Zenodo has archived the release, cite it through a pull request: the version DOI (listed by `https://zenodo.org/api/records?q=conceptrecid:23179199&all_versions=true&sort=mostrecent`) and `date-released` in `CITATION.cff`, and the version, the month and the DOI of the citation in `README.md` and `docs/index.md`
