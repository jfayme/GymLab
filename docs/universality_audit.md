# Universality audit: what is hard-coded from Shields or the HER data set

> **Status, 27 November 2026: fixed (D-056)**, except the catalogue's missing component classes (G), which need sourced values. The findings below are kept as found.

26 November 2026 (D-055). The question: which parts of the pipeline encode facts of the two
anchor data sets (Shields et al. direct arylation; Burger et al. photocatalytic hydrogen evolution,
HER) instead of logic that carries over to a similar, but not identical, catalysis problem.
Method: a search of `gymlab/` for data-set names, factor names, process names, descriptor names and
numeric constants, then a reading of each hit. No code was changed by this audit. The fixes are
queued until tonight's long runs finish, because the runners re-import the code for every task.

## Verdict in one paragraph

The calibration and validation logic is largely general. It covers descriptor scaling, centring on
the design, sign-free slopes, the cliff screen, structure selection, the prior predictive rules
and the lifecycle default. Six things are not yet general:

1. Physical roles (temperature, concentration, loading, time) are recognised by **factor name**.
2. The **censoring convention** of the Shields file is written into the likelihood.
3. A few **defaults** silently assume Shields values.
4. The **percent-yield scale** is assumed throughout.
5. The **steps scoped to Shields** by the plan use Shields factor lists.
6. The **formulation (HER) model** is a bespoke model of one system, not a template built from
   the configuration.

None of these changes the Shields version 2 runs.

## A. Hard-coded facts that should move to the configuration

| # | What | Where | Why it matters | Fix | Changes Shields v2? |
| --- | --- | --- | --- | --- | --- |
| A1 | Temperature, concentration, catalyst loading and time are recognised by the factor's name | `worlds/design.py:32` (`GEOMETRIC`), `:84–87` and `:131`; `calibrate/model.py:145–158`; `worlds/sampler.py:109–127` | A chemistry that names its factor `temp_C` or `T` silently loses its Arrhenius term, with no error. The same holds for concentration (order), loading and time | A `quantity:` field on condition and amount factors (`temperature`, `concentration`, `time`, `loading`), required for any factor the kinetics uses, and checked by the schema; the names stay as a fallback | No (the names match) |
| A2 | Upper censoring is fixed at 99.5, and values ≥ 100 are read as saturated | `calibrate/model.py:56` and `:458–464`; `calibrate/select.py:200–206` | Each configuration declares `measurement.censor_high`, but the model ignores it. A data set that reports saturation as 99, or HPLC values above 100, would be mis-censored | Read the limit and the censoring rule from `measurement` | No (Shields declares 99.5) |
| A3 | The detection limit lives in two places | `configs/priors/*.yaml` `noise.lod` and `measurement.censor_low` | The two values can disagree without warning | One source, `measurement.censor_low`, with a schema check | No (both 1.0) |
| A4 | T2 substrate amounts have silent defaults that differ between model and world | `calibrate/model.py:170–179` (base ratio from the priors' `b_equiv_from`: Shields `imidazole_equiv` = 2.0) and `worlds/sampler.py:132–133` (`substrate_b_equiv`, otherwise **1.5**; a0 otherwise 0.2 M) | A Shields T2 prior world would use 1.5 where the model uses 2.0. It is dormant, because Shields runs T1 | One shared function, and an error instead of a default when T2 lacks the values | No (T1) |
| A5 | Concentration when the chemistry has none: the encoder fills 0.1 M, the model's reference is 1.0 M | `worlds/design.py:88`; `calibrate/model.py:145` and `:160` | Harmless only because Reizman's priors say `order: none`. A new priors file without that line would shift every ln k by order × ln 0.1 | Derive "has an order term" from the presence of a concentration factor | No |
| A6 | The reaction time is in the priors file (`t_rxn_h: 24`) | `configs/priors/shields_direct_arylation.yaml:6` | It is an experimental fact (Shields SI p. 61), not a belief, and it belongs with the fixed conditions and their sources | A `reaction_time` fixed condition, read by the priors | No |

## B. Percent-yield assumptions (general for yield data, not beyond)

The class the user cares about, "other catalysis reactions", mostly reports yield in percent. There
these rules transfer. For another observable (selectivity, ee, turnover number, µmol of H₂) they need
a definition relative to the observable's range.

| What | Where | Configurable now? |
| --- | --- | --- |
| Active means yield ≥ 10% (cliff screen) | `calibrate/threshold_screen.py:48` | Yes: `structure.gate_screen.y_cut` in the priors file |
| Inactive below 10% (sparsity dial, prior predictive) | `worlds/dials.py:46`; `calibrate/prior_predictive.py` | Prior predictive limits yes; the dial's cut no |
| Saturated above 99% (prior predictive) | `calibrate/prior_predictive.py` | Yes, via `prior_predictive` |
| A cliff is a jump of ≥ 30 yield points (M10) | `viz/fingerprint.py:150` | No |
| yield = 100 × selectivity × conversion | T1 template (`kinetics/reduced.py`) | By template |

Fix: take the scale from `measurement` (range, unit) and express each cut as a fraction of it.

## C. Mechanistic template assumptions (declared per chemistry, by design)

These are model choices, not data-set facts, and each chemistry chooses them. They hold for
single-product homogeneous catalysis. They do not cover selectivity between products,
enantioselectivity, heterogeneous catalysis or photoredox; T6 and future templates cover those.

- T1's processes are turnover, a side reaction and catalyst deactivation (`cat`, `side`, `dec`).
  The names are template vocabulary used throughout the model, so a T1 chemistry must declare them.
- The reduced closed form assumes the substrate is far below its binding constant. It is tested
  against the ODE, and the saturation module and T2 relax it.
- The side reaction shares the catalytic intermediate (D-034's centring). It is configurable
  (`side_delta_sd`), but it is wrong for an uncatalysed side reaction, which should switch it off.
- Random-effect pairs and matching pairs are declared per chemistry (Shields: ligand × base). There
  is no default rule for a new chemistry; one could be "pairs of components that meet in the same
  step", but that needs chemical knowledge.

## D. Scoped to Shields by the plan (acceptable, but label or generalise later)

- M9, M10, the reference fit and sensitivity checks (P1.8), the extended test (P1.9) and the
  development viewer (P1.10) use `validate/protocol.py:48–50` (`DESIGN`, `COMPONENTS`, `CONDITIONS`)
  and `viz/fingerprint.py:167–168`. The plan scopes these to Shields. The protocol itself already
  takes its factors from the configuration (P1.11).
- The `alt_descriptors` sensitivity variant names Shields descriptors (`validate/sensitivity.py:96–102`).
  It should become a per-chemistry `sensitivity` block.
- Only Shields is playable on the website (`episode/runner.py:39`), and several command-line
  defaults are Shields.

## E. The HER formulation model is bespoke

`calibrate/formulation_model.py` hard-codes the Burger system:

- the ten component names (`AMOUNTS`, line 37) and the dispensing bounds (5 mg, 5 mL; line 55);
- the baseline recipe (0.0805 M cysteine; line 77);
- the acid-base systems (cysteine with three pKa values, silicate with two; lines 121–152);
- P10's absorbance, the neutral thiol's donor activity ω, and donor saturation;
- it reads `her_photocatalysis.yaml` by name (line 111).

The general part is `kinetics/latent.py`: acid systems, the charge balance, ionic strength and
Beer–Lambert light shares take species as inputs. To carry over to another photocatalytic
formulation, the T6 world must be compiled from the configuration: which components are
absorbers, donors, acids and bases, and with which pKa and absorptivity tables. That is
substantial work, in the scope of Phase 2.

## F. Specific by nature (no change needed)

The data adapters: `data/shields.py`, `data/hypbo.py`, `data/hypbo_hypotheses.py`, `data/raw.py`,
`data/grids.py`, `validate/audit.py`, `validate/splits.py`, `validate/reference.py` (EDBO
trajectories) and `descriptors/build.py` (kraken). Priors files are per chemistry by design;
their values (activation energies, lifetimes relative to the reaction time) follow general rules.

## G. Coverage, not logic

- The descriptor catalogue has phosphines (kraken, 1,558), 27 solvents, anions, cations, dyes and
  salts. It has no class for substrates (aryl halides, amines, boronic acids), nitrogen or carbene
  ligands, metal precursors or additives. P1.11 met this gap. The MLIP route can compute sterics for
  new molecules.
- The validation subsample sizes are absolute (25, 50, 100; `validate/subsample.py:18`). A data set
  of about 90 points, such as Reizman, cannot take n = 100. Fix: cap the sizes at a share of the data.

## What is already general (for balance)

- Descriptors are standardised on catalogue-wide median and IQR, never on one data set.
- Temperature and concentration are centred on the design's medians.
- Prior centres are set relative to the reaction time (half-life near the reaction time).
- Slopes are sign-free by default (D-052), and gates are proposed by the screen from the data (D-047).
- Structure selection runs inside each subsample. The prior predictive rules (D-051) and the
  lifecycle default (D-051) are general.
- The validation protocol reads its factors and data from the configuration (P1.11).
- The sparsity dial and truth isolation are general.

## Queue (after tonight's runs)

1. A1 (`quantity:` field), A2 and A3 (censoring and LOD from `measurement`), A4 and A5 (one source for
   T2 amounts, order term from the factors). These are small, testable, and neutral for Shields.
2. B: cuts relative to the observable's declared range.
3. D: fingerprint and sensitivity variants from the configuration.
4. G: subsample sizes capped by data size.
5. E: compile the T6 formulation world from the configuration (Phase 2 work).
