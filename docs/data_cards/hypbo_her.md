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

## To resolve in P0.3

- The units of each component column (volume of stock in mL? mass for the solid P10?), and how they relate to Burger et al.'s `_to_dispense` and `_dispensed` columns.
- What "BB" and "SC" are, and why SC's maximum (33.2) exceeds BB's (21.1). The `Who` column suggests the person who ran the experiments; HypBO's authors include Sam Carruthers (Hypbo.pdf, PDF p. 1), and Burger et al.'s first author is Benjamin Burger.
- The row with a negative NaOH amount.
- The unit of `Target` (Burger et al. report µmol of H₂).
- How the 677 BB rows relate to the 595 rows of Burger et al.'s Supplementary Data.
