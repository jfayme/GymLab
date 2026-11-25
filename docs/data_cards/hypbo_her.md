# Data card: HypBO packaging of Burger et al. (photocatalytic hydrogen evolution)

**Tier:** calibration and validation from BB; a stratified 10% of BB is set aside as the test tier at the start (plan, Section 6.6). SC is a separate batch with its own offset (Section 8.3).

**Source:** HypBO, commit `c3293fe8041c6d312e2476a6a93d0465f5f79981`, folder `resources/functions/Burger et al. 2020/data/`. Licence: MIT (repository). The data originate from Burger et al., *Nature* **583**, 237–241 (2020); see [burger2020](burger2020.md).

## Files in `data/raw/hypbo/`

| File | SHA-256 | Shape | Content |
| --- | --- | --- | --- |
| `her_data_bb.csv` | `db0f3ebcd68eef776598837822c6e08a277e75d415723d88e18fac3194e63cfc` | 677 × 12 | Unnamed index, ten component columns, `Target` |
| `her_data_combined.csv` | `75b48164691b4f8c56480c72ac76d56f940d6ee9e208545127120e78dad531b3` | 1,109 × 12 | `Who` (BB 677, SC 432), ten component columns, `Target` |
| `her_data_sc.xlsx` | `5f0096e74caafd908e416a8c43ccbec44a4143bd231788e7ec4641d2fe5da0c4` | sheet `overview`, 432 × 12 | Unnamed index, ten component columns with different spellings, `Target` |

## Columns

| Component | Column in `her_data_bb.csv` / combined | Column in `her_data_sc.xlsx` | Name in HypBO `her_function.py` |
| --- | --- | --- | --- |
| Acid Red 87 | `AcidRed871_0gL` | `AcidRed87_1gL` | `AcidRed871_0gL` |
| L-cysteine | `L-Cysteine-100gL` | `L-Cysteine_100gL` | `L-Cysteine-50gL` |
| Methylene blue | `MethyleneB_250mgL` | `MethyleneBlue_250mgL` | `MethyleneB_250mgL` |
| NaCl | `NaCl-3M` | `NaCl_3M` | `NaCl-3M` |
| NaOH | `NaOH-1M` | `NaOH_1M` | `NaOH-1M` |
| P10 photocatalyst | `P10-MIX1` | `P10-MIX1` | `P10-MIX1` |
| PVP | `PVP-1wt` | `PVP_1wt` | `PVP-1wt` |
| Rhodamine B | `RhodamineB1_0gL` | `RhodamineB_1gL` | `RhodamineB1_0gL` |
| SDS | `SDS-1wt` | `SDS_1wt` | `SDS-1wt` |
| Sodium silicate | `Sodiumsilicate-1wt` | `Sodiumsilicate-1wt` | `Sodiumsilicate-1wt` |

The column names encode stock concentrations (for example "1M", "100gL", "1wt"). The L-cysteine stock is "100gL" in the data files but "50gL" in HypBO's own code, which is the discrepancy flagged in the plan (R11).

HypBO's search bounds (`her_function.py`) are 0–5 for every component and 1–5 for P10. The code also has a recorded optimum `xopt` and evaluates its pickled GP emulator. That pickle is never loaded here (CLAUDE.md).

## Emulator recipe (for P2.4)

`virtualize.py` fits a scikit-learn GP (Matérn 5/2 with ARD, length scales initialised at 0.25, 0.2 for P10; × ConstantKernel; + WhiteKernel; `n_restarts_optimizer = 100`, `random_state = 1`). It reads `her_data_{suffix}.csv` with `suffix = "sc"`. **That file does not exist** (SC is an `.xlsx` file), and the stored model is `virtual_model_combined.pkl`. So the published recipe does not obviously reproduce the stored emulator; P2.4 must establish which data the pickle was trained on without loading it.

## Resolved in P0.3

"PDF p." is a page of the Burger et al. article PDF; "SI p." is the printed page of its SI.

| Fact | Finding | Source |
| --- | --- | --- |
| Units of the component columns | **P10 in mg** (solid). **All other components in mL of stock solution**, within a constant **5 mL** of liquid made up with water | Fig. 4 legend, PDF p. 4: "the mass (in milligrams for P10) or volume (millilitres for all other components) dispensed". PDF p. 3: "a constant liquid volume (5 ml)", dispensing resolution 0.25 mL (liquids) and 0.2 mg (solid). In the Burger SI data, every row's target volumes (water included) add up to exactly 5.00 mL, and the measured volumes to 4.905–5.095 mL |
| Recorded amounts | **Measured (gravimetric) amounts, not targets.** About 70% of liquid values sit on the 0.25 mL grid; none equals a Burger `_to_dispense` row | Comparison with Burger SI data (below); liquid dispensing is measured gravimetrically (SI p. 11) |
| Stock concentrations | As encoded in the labels: Acid Red 87 1.0 g/L, L-cysteine 100 g/L, methylene blue 250 mg/L, NaCl 3 M, NaOH 1 M, PVP 1 wt%, rhodamine B 1.0 g/L, SDS 1 wt%, sodium disilicate 1 wt%. **Neither paper nor SI tabulates them**; see the open questions | Column names; HypBO `her_function.py` says L-cysteine 50 g/L |
| `Target` | **µmol of H₂ evolved in a 60 min photolysis** (numerically µmol h⁻¹) | Equal to `hydrogen_evolution_micromol` in the Burger SI data for all 581 matched rows; photolysis 60 min (Extended Data Fig. 6 legend, PDF p. 13) |
| What BB is | **The robot's autonomous search in Burger et al.**: 43 batches, 688 experiments, of which 11 were discarded, leaving 677 = the BB row count | Methods, PDF p. 6. "BB" matches the first author's initials (Benjamin Burger), but no source says so |
| BB row structure | 581 rows equal Burger SI data rows exactly (all ten amounts and the H₂ value). The other 96 are the first 16 rows (batch 1, chosen at random, if the file is in run order, as the match pattern suggests) and 80 rows that hold only P10 (4.9–5.3 mg) and L-cysteine: the **baseline controls**, "two samples per batch" (PDF p. 3). Batch 1 has 2 more such rows, so BB holds **84 baseline replicates** | Comparison below; PDF p. 3 |
| Irradiation and other conditions | LED panels (400–700 nm) plus BL368 fluorescent tubes, from below; rack at 20.6–23.5 °C; 10 mL headspace vials purged with N₂ and crimp-capped; headspace GC | SI p. 17; Methods, PDF p. 6 |
| Negative NaOH row | **SC row 3** (`her_data_sc.xlsx` row 2; combined-file index 679): NaOH = −0.08 mL, other amounts ordinary. BB has no negative amounts | Data. Decision: **drop the row** (D-019) |
| `her_data_combined.csv` | Exactly the BB file followed by the SC workbook, same order and values | Data |

### Comparison with the Burger SI data (structure only)

Each BB row was matched to the SI data's `_dispensed` columns. The maximum absolute difference over the ten components is zero for 581 rows, and the H₂ values agree exactly. The SI data are therefore the BB search experiments without batch 1 and without the baseline controls (677 − 16 − 80 = 581). The SI data's last 14 rows (indices 581–594) match no BB row: their nearest BB rows differ by 0.03–0.52 mL. What they are is open.

### The SC subset

- 432 rows with the same ten components. The column spellings differ (`AcidRed87_1gL`, `L-Cysteine_100gL`, …) but the labels give the same stock concentrations.
- Amounts are measured values like BB's: about 67% of liquid values are on the 0.25 mL grid.
- Totals stay within 5 mL. P10 runs from 0.92 to 5.67 mg (BB: 0.98–5.30).
- 54 rows hold only P10 and L-cysteine (BB: 84).
- SC spreads over more components per row than BB. For example, NaCl appears in 43% of SC rows against 15% of BB rows, and each dye in 14–17% against 5–6%.
- Neither paper mentions SC. HypBO's author list includes Sam Carruthers (Hypbo.pdf, PDF p. 1), and `Who` = "SC" matches those initials, but no source says so.

## Open questions (STOP 0)

1. **L-cysteine stock concentration.** The labels say 100 g/L and HypBO's code says 50 g/L. The baseline controls hold about 0.47–0.63 mL of L-cysteine in 5 mL. The paper's baseline is "5 mg P10 in 5 ml of 20 g l−1 l-cysteine" (PDF p. 3), which would need a stock of about 200 g/L at 0.5 mL (or 1 mL at 100 g/L). The data, the labels and the paper do not agree. This matters for the donor saturation and pH models (Section 8.3). Ask the authors.
2. **What SC is.** Who ran it, when, with what P10 batch, lamp and protocol, and why its maximum (33.2) exceeds BB's (21.1). Not stated in either paper. The plan's response (Section 15) is to ask the HypBO authors and validate on BB only meanwhile.
3. **1,119 against 1,109.** HypBO's paper says its emulator was fitted on "a total 'ground truth' dataset of 1119 experimental observations supplied by the authors of [Burger et al., 2020]" (Hypbo.pdf, Section 4.3, PDF p. 6). The combined file has 1,109 rows.
4. **The 14 unmatched rows at the end of the Burger SI data** (indices 581–594).
5. **Which data trained `virtual_model_combined.pkl`** (see the emulator recipe above). This needs settling before P2.4.

## Notes for Phase 2

- The 84 BB baseline replicates are the only replicates in either chemistry. They could separate measurement noise from model error (compare R6), but they are validation-tier rows unless they fall in a calibration subsample, so they cannot inform a prior. The published baseline, 3.36 ± 0.30 µmol (PDF p. 3), is a literature value and can.
