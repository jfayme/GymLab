# Descriptor note: photocatalytic hydrogen evolution (HypBO packaging of Burger et al.)

Task P0.5 (EXECUTION_PLAN.md, Section 4.2, rule 2). Written on 25 November 2026, **before any fit and before the Phase 0 data audit** (P0.6). No H₂ values were used for the choices below.

## Disclosure: this note is not blind

To resolve units (P0.3), I read passages of Burger et al. that report results. Among them: the published best formulation (PDF p. 3, Fig. 3 legend), and which components the search selected or deselected (PDF pp. 3–4: NaOH and sodium disilicate favoured; NaCl a small positive effect; dyes and surfactants deselected). The signs below are argued from mechanism, and they also agree with those published outcomes. I cannot show that they would have been chosen without that knowledge. **The PI should decide whether the pH-related sign stays signed** (open question for STOP 0). Everything that the published outcome alone would motivate is left unsigned.

## How this world differs from Shields

The ten factors are **amounts** (P10 in mg, the rest in mL of stock within 5 mL; [data card](data_cards/hypbo_her.md)), not categorical components. So there are no component descriptors to standardise. The "descriptors" of this world are:
- the physical constants that turn amounts into latent states (pKa values, absorptivities, CMC, ionic-strength factors), which come from catalogue v0 classes `photocatalyst_dye` and `salt_surfactant_polymer`;
- the latent states themselves (pH, ionic strength, light share, dispersion; Section 8.3).

Rule 1's limits (at most 3 per class and 6 in total) apply to the latent states and amounts that enter rate constants: four latent states, plus P10 and L-cysteine through the T6 rate law.

## Latent states and the constants they need

| Latent state | Inputs (configuration) | Constants (catalogue v0) | Status |
| --- | --- | --- | --- |
| pH (charge balance) | NaOH, sodium disilicate, L-cysteine | L-cysteine pKa 1.71, 8.33, 10.78 (Merck Index via HSDB; Williams p. 12); silicate "H3SiO3 10.0" (Williams p. 2, species ambiguous); water autoionisation | **Blocked in part:** the L-cysteine stock concentration is an open question (100 g/L label against the paper's baseline), and the silicate speciation needs a cleaner source |
| Ionic strength | NaCl, NaOH, sodium disilicate | I per mol: NaCl 1, NaOH 1, Na₂Si₂O₅ 3 (nominal, full dissociation) | Usable; the silicate value is approximate |
| Light share absorbed by P10 | P10, Acid Red 87 (eosin Y), methylene blue, rhodamine B | ε_max and λ_max per dye (PhotochemCAD/OMLC, Prahl); P10 optical gap 2.62 eV (Sachs 2018) | **Incomplete:** the lamp is broadband (LED 400–700 nm plus BL368 tubes), so a single "ε at the irradiation wavelength" does not exist. Phase 2 must integrate over the lamp spectrum (Burger SI Fig. S24) and the dye spectra. P10 has no molar absorptivity (it is a solid suspension) |
| Dispersion | SDS, PVP, ionic strength | SDS CMC 8.2 mM at 25 °C (Mukerjee and Mysels via Wikipedia); PVP molar mass unknown | Partly open (PVP grade) |

## Expected signs (on H₂ evolved)

| Effect | Expected sign | Prior | Reason |
| --- | --- | --- | --- |
| P10 amount (through the T6 scale and light absorption) | **+**, saturating | signed through the template | More photocatalyst absorbs more light until absorption saturates; then scattering and aggregation flatten or reverse the gain (saturation operator) |
| L-cysteine amount (donor) | **+**, saturating | signed through the template | It is the sacrificial hole scavenger; without a donor no H₂ evolves. The rate saturates in donor (T6: k_q·Q_eff / (k_q·Q_eff + k₀)) |
| pH (from NaOH and disilicate) on the active donor fraction | **+** (through speciation) | **signed, PI to confirm** (disclosure above) | Deprotonation of the thiol gives the thiolate, a much stronger reductant, so the active donor fraction rises with pH around the thiol pKa (8.3 by most assignments; HSDB labels its constants differently). The speciation operator encodes this direction structurally |
| Ionic strength (NaCl) | open | unsigned | It may help adsorption of dyes or donor onto the polymer (+), or salt out and aggregate the hydrophobic polymer (−) |
| Dyes (eosin Y, rhodamine B, methylene blue) | open | unsigned; default `dial` (R11) | Sensitisation through energy or electron transfer (+) competes with the inner-filter effect, which takes light from P10 (−). This is where the alignment dial acts |
| SDS, PVP (dispersion) | open | unsigned; default `dial` (R11) | Better wetting and dispersion of the hydrophobic polymer (+) against blocking of surface sites or excess foaming (−) |
| Sodium disilicate beyond its pH effect | open | unsigned | Burger et al. proposed hydrogen-bonding anchoring of donor or dyes (PDF p. 3, fifth hypothesis); there is no independent direction |

No signs are written into `configs/chemistry/her_photocatalysis.yaml` yet: its process list is provisional (D-014). They are encoded when P2.2 fixes the processes.

## Data facts that constrain the model (from P0.3)

- **SC is a separate batch** with its own offset (Section 8.3). Its meaning is unresolved.
- **BB contains 84 baseline replicates** (P10 and L-cysteine only). They are the only replicates in either chemistry. They are validation-tier rows unless drawn into a calibration subsample, so they cannot inform a prior. The published baseline, 3.36 ± 0.30 µmol (Burger et al., PDF p. 3), can inform the noise prior.
- The amounts are gravimetric measurements, so they are used as recorded; the 0.25 mL targets are not used.
