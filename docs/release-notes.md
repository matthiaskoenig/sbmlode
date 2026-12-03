# Release notes

What changed in every version of sbmlode, the newest first. The notes of a version are the text of its [release on GitHub](https://github.com/matthiaskoenig/sbmlode/releases), where the source of that version is archived.

## 0.3.4

sbmlode 0.3.4 reads models with python-libsbml 5.22.0. Nothing changes in the code sbmlode writes.

### Dependencies

- `python-libsbml` is 5.22.0 or newer, formerly 5.21.2. [libsbml 5.22.0](https://github.com/sbmlteam/libsbml/releases/tag/v5.22.0) fixes a segmentation fault on a recursive function definition, the writer of a lambda without children, the evaluation of the base of a logarithm, the handling of `id` and `name` at SBML L3V2 and memory leaks.
- No code of sbmlode worked around a defect libsbml 5.22.0 fixes, so none is removed: the walks without recursion stay, since the reader of libsbml still nests a flat n-ary sum as deeply as it is long ([sbmlteam/libsbml#522](https://github.com/sbmlteam/libsbml/issues/522) is open), and so does the reading of a non-ASCII path on Windows through python.

## 0.3.3

sbmlode 0.3.3 reads and writes the wide math of a model. libsbml reads the flat n-ary sum of a MathML document as a chain of binary nodes, so an assignment rule which sums 1,200 parameters is math 1,200 levels deep: the documents of such a model failed with a `RecursionError`, which the user was shown as "maximum recursion depth exceeded", and dropping the zero terms of such a sum copied the square of its length in nodes. The walks of the printers and of `astutil` carry a stack of their own now, a chain of 20,000 terms renders in every format in under a second, and math which nests genuinely deeper than the printers can read is refused with a message which says so.

### Fixes

- **The printers walk a chain without recursion.** The engine of the printers walks the chains of sums, differences, products and quotients, and the terms of a sum, with a stack of its own, so a sum or a product of any width is written while an operand still costs the levels it nests itself. Both paths end in the same `_operation`, the one place which writes those operators, so the text of a chain is the one the recursion wrote. The walks of `astutil` (`negated`, `drop_zero_terms`) and the notes of the analysis are iterative as well.

- **Dropping the zero terms of a sum copies a node at most once.** The terms which are 0 after a `rateOf` of a constant was replaced by it were dropped by copying the children of every node of the chain, and every copy was held until the level above was built: a sum of 5,000 terms took 23 seconds and 14 GB, and one of 20,000 terms was killed by the kernel before it answered. A node which is no sum stays where it is and only puts the new math of a rewritten child in the place of that child, and a sum is replaced by the signed sum of its terms, which copies only a child which was not rewritten. The analysis of a sum of 20,000 terms with a `rateOf` among them takes 1.2 seconds and 23 MB, where the analysis of the same model without the `rateOf` takes 0.8 seconds. Nothing is detached from the original math and the ownership of the nodes is as it was.

- **The negation of a single term is not written and read back.** A rewriting carries the sign of the math it answers, so the node above folds it into the sign of its own term or negates the math once. The sign is deferred only where `negated` writes a negation as a minus in front of the math, which `_negation_wraps` answers and `negated` itself asks, so the rule has one description and the text of every other sum is the one it was.

- **Math which is too deep is refused and no longer raises a `RecursionError`.** What stays recursive is the printing of the constructs which nest genuinely, the rules of differentiation and the root function of a trigger; their depth is checked against `astutil.MAX_DEPTH` before they read the math. The limit is 100 levels, a third of the 330 levels the printers read on CPython 3.15, measured. Math which nests deeper is refused with an `UnsupportedMathError` which names the depth of the math, the element it belongs to where the analysis knows it, and what to do about it.

- `UnsupportedMathError` moved to `astutil`, which the analysis and the printers share, and is re-exported where it was.

## 0.3.2

sbmlode 0.3.2 writes the documents of a model with a function of the distrib package. A document lists the constructs the ODE system does not express in a section of its own, but its printers could not typeset the math of a distrib function, so the document of such a model failed with an `UnsupportedMathError`, e.g. a random initial value `uniform(0, 1)`.

### Fixes
- the LaTeX, typst and markdown documents (and `OdeSystem.typeset`) typeset the twelve functions of the distrib package as an upright operator with their name in SBML and their arguments, `\operatorname{uniform}(0, 1)` in LaTeX and markdown, `op("uniform")(0, 1)` in typst, a truncated distribution with its bounds after the parameters, `normal(mean, sd, min, max)`; the function stays in `OdeSystem.unsupported` and in the section of the unsupported constructs, a numerical format still refuses it

## 0.3.1

sbmlode 0.3.1 is a security release of its development tooling: the uv with which the lock, the tests and the release are made no longer trusts the emSign root CA whose intermediate keys were compromised. The package and the code it writes are unchanged.

### Security
- uv 0.13.4 in continuous integration, in the release workflow and in the lock (the uv of tox-uv), whose bundled CA store drops the emSign root ([GHSA-hq85-5cpj-mr62](https://github.com/advisories/GHSA-hq85-5cpj-mr62)); certifi before 2026.10.19 has the same root ([GHSA-6q48-6c7w-9gw2](https://github.com/advisories/GHSA-6q48-6c7w-9gw2)), but certifi is in neither the runtime nor the development dependencies of sbmlode, so no floor is needed

### Development
- continuous integration runs the tests on python 3.14 only, on linux, macos and windows, cancels a superseded run and caches the interpreters and the TeX packages; the other python versions and `lowest` run locally with `tox run-parallel`, dependabot proposes its updates monthly
- the tox environments run pytest in parallel with pytest-xdist (`--dist loadgroup`, the julia and R batches of a module on one worker); the reverse mode of `DirectAdjoint` is marked `slow` and runs locally only
- ty 0.0.85

### Documentation
- the design documents and the plans of coding agents are removed from `docs/design/`

## 0.3.0

sbmlode 0.3.0 writes the ODE system of an SBML model as python code of [JAX](https://docs.jax.dev), which [diffrax](https://docs.kidger.site/diffrax/) simulates: `jax.jit` compiles the simulation, `jax.vmap` batches it over constants and initial states, and `jax.grad` and `jax.jacfwd` differentiate it, a model with events included. It passes every case of the SBML test suite which it supports and libroadrunner simulates. sbmlode requires python 3.12 or newer, as jax does.

The archived software for this release is available on [Zenodo](https://doi.org/10.5281/zenodo.23190834).

### New features
- the format `diffrax` ([#8](https://github.com/matthiaskoenig/sbmlode/issues/8)), written with `system.write("model.py", fmt="diffrax")` (`.py` stays the suffix of `python`): `initial_values(p)`, `f_dxdt(t, x, p)` (a vector field of diffrax), `f_y(t, x, p)`, the functions of the events, and with `simulator=True` `simulate(ts, p, x0, ...)`, which returns a `Simulation` of the output times, states, assigned values and constants, and `to_frame`, its pandas `DataFrame`; the file switches JAX to float64 on import
- the events of SBML in JAX: delays, priorities, persistence, the initial values of the triggers, the values from the trigger time and cascades, on arrays of fixed shapes (`max_segments`, `max_pending`), in loops of the kind the `adjoint` of diffrax differentiates (`RecursiveCheckpointAdjoint` for `jax.grad`, `ForwardMode` for `jax.jacfwd`, `DirectAdjoint` for both); the derivative includes the shift of an event time with the constants
- `default_solver()`, `diffrax.Kvaerno5` with `Chord`, a chord method which ends at an increment below `kappa` ([patrick-kidger/diffrax#782](https://github.com/patrick-kidger/diffrax/issues/782)); the steps of a model without events end at the output times
- `JaxPrinter`, the dialect `jax` of the math, which JAX traces: `jnp.where` for `piecewise`, the logic of `jnp`, float literals and `jnp.power`
- the extra `diffrax` (jax, diffrax, equinox, optimistix, pandas), which the generated code runs with
- `scripts/ode_report.py --format diffrax`, the pass rate of the diffrax code over the SBML test suite: all 1481 cases which are supported and which libroadrunner simulates

### Documentation
- a section of the guide on the diffrax code, with `jax.jit`, `jax.vmap`, `jax.grad` and `jax.jacfwd` and a solve of one's own, the conventions of the formats in a compact table, the diffrax code of the repressilator and its row in the verification table
- the design of the diffrax export, `docs/design/2026-10-06-diffrax-export-design.md`

### Breaking changes
- python 3.11 is no longer supported, sbmlode requires python 3.12 or newer

## 0.2.0

sbmlode 0.2.0 writes the ODE system in the native quantities of the SBML state variables: a species is a state in amount or in concentration as the model declares it, also in a compartment whose size changes. This changes the system and its typed target, see the breaking changes.

### New features
- a species in concentration in a compartment whose size changes stays in concentration: its ODE is the one of SBML Level 3 Version 2, section 3.4.6, the reaction terms divided by the size minus the dilution `S/V dV/dt` (`Ode.size_rate`); a boundary, constant or not reacting species in such a compartment keeps its amount and is diluted alone (origin `dilution`) ([matthiaskoenig/sbml4humans#114](https://github.com/matthiaskoenig/sbml4humans/issues/114))
- the rate of the size of a compartment `dV/dt` is an assignment of its own (origin `size_rate`, `OdeSystem.size_rates`, a symbol of kind `rate` whose source is the compartment, typeset as the derivative of the compartment): the right hand side of its rate rule, or the derivative of its assignment rule by the chain rule; a size with an assignment rule of constants only is constant, a rule which cannot be differentiated is the unsupported construct `rate of an assigned size`
- `astutil.derivative(ast, variable)`, the symbolic derivative of a math, simplified
- an event which changes a size rescales every species in concentration of the compartment with the size after the event, also when it changes a parameter of the assignment rule of the size; the code writes the function `event_sizes_<id>` of these sizes
- `rateOf` of a species in concentration in a variable compartment and of a size with an assignment rule

### Documentation
- the logo of sbmlode in the README, the documentation, the release notes and as favicon

### Breaking changes
- `OdeSystem.amounts`, `Quantity.amount_of`, `Ode.amount_of`, the origin `concentration` and the section `amounts` of the typed target and of the documents are removed, a species is never replaced by its amount `n_S`
- `TypesetEventAssignment` has no field `species`, its `conversion` is `None` or `resized`
- the code context of an event assignment has `divisor_index` into the new list `sizes` of the event instead of `divisor_position`

## 0.1.0

We are pleased to release the first version of sbmlode, the ODE export of sbmlutils as a package of its own. sbmlode writes the system of ordinary differential equations of an SBML model as python, julia and R code which simulates it and as typst, LaTeX and markdown documents which describe it. It depends on python-libsbml and jinja2 only, so that a tool which only needs the equations of a model, such as [SBML4Humans](https://sbml4humans.de), does not install the model building of sbmlutils.

### New features
- the ODE export of sbmlutils 0.14.0 (`sbmlutils.converters.ode`, [matthiaskoenig/sbmlutils#492](https://github.com/matthiaskoenig/sbmlutils/pull/492)) as the package `sbmlode`: `OdeSystem.from_sbml(source)`, `render(fmt, **options)`, `write(path)` and `render_template(template)` in the formats python, julia, R, typst, LaTeX and markdown, with the same output apart from the line which names the version that wrote it
- `OdeSystem.typeset(dialect, symbols, wrap)` returns the typeset system as typed data instead of a document: the ODEs, the reaction rates, the assignment rules, the function definitions, the initial values and the events with their left hand sides and right hand sides in LaTeX or typst, which an application lays out itself; the documents of typst, LaTeX and markdown are rendered from it
- `wrap(symbol, typeset)` is called for every symbol the typeset math writes, including the rate `v` of a reaction and the amount `n` of a species, so that an application can turn a symbol into a link to its element; `Symbol.element` names the element of the model a symbol stands for, the reaction and the id of a local parameter which the analysis renames

### Packaging and development
- the package reads and flattens a document with libsbml alone (`sbmlode.io`) and writes the units of a model without pint (`sbmlode.units`)
- the tests download the semantic cases of the SBML test suite 3.4.0 once into the cache directory, or read the directory `SBMLODE_TESTSUITE` names; `SBMLODE_JULIA` and `SBMLODE_RSCRIPT` set the commands of julia and R
- continuous integration runs the suite on Linux, Windows and macOS, the generated R code with deSolve and the documents with tectonic and typst for every pull request, and the julia code for a release and on demand; the documentation is published at <https://matthiaskoenig.github.io/sbmlode>
