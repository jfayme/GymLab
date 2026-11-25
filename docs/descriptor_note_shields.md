# Descriptor note: Shields direct arylation

Task P0.5 (EXECUTION_PLAN.md, Section 4.2, rule 2). Written on 25 November 2026, **before any fit and before the Phase 0 data audit** (P0.6). No reaction outcomes were used to choose the descriptors or write the signs below. The descriptor statistics come from catalogue v0 ([descriptor_catalogue_v0.md](descriptor_catalogue_v0.md)), which reads descriptor values only.

## Disclosure: this note is not blind

While resolving the fixed conditions (P0.3), a text search of the Shields SI showed one line from its results figures (Fig. S52, SI p. 75): the ligand CgMe-PPh "was uniformly important" in the top conditions. I stopped reading results pages after that. The Shields dataset is also widely published (R4), and the author of this note (Claude Code) may have seen analyses of it in training. The signs below rest on mechanistic arguments, each stated. The PI should judge whether any of them looks like recall rather than reasoning, and may unsign it.

## Reaction and mechanism assumed

Pd-catalysed C–H arylation of 1-methyl-1H-imidazole-4-carbonitrile with 1-bromo-2-fluorobenzene, using [Pd(allyl)Cl]₂ (4.5 mol% Pd), a monodentate phosphine (5 mol%) and a carboxylate base (3 equiv.), for 24 h ([data card](data_cards/shields.md)). The assumed cycle is:

1. oxidative addition of ArBr to a low-coordinate Pd(0)L;
2. carboxylate exchange at Pd(II);
3. **concerted metalation–deprotonation (CMD)**, in which the carboxylate removes the C–H proton as Pd–C forms;
4. reductive elimination.

The Shields SI states that "the accepted mechanism for this direct arylation suggests the presence of an open coordination site on the metal center is important for achieving reactivity". It cites the CMD literature (refs 28 and 29: Lapointe and Fagnou, *Chem. Lett.* 2010; Gorelsky, Lapointe and Fagnou, *J. Am. Chem. Soc.* 2008), and bidentate ligands were excluded on that ground (SI pp. 58–59).

## Descriptors chosen (6 of at most 6; at most 3 per class)

| Factor | Descriptor | Class (catalogue v0) | Unit | Why this one |
| --- | --- | --- | --- | --- |
| ligand | `vbur_min` | phosphine (kraken DFT) | % | Steric gate. %Vbur of the least hindered conformer measures how crowded the metal is, so it decides whether a monoligated L₁Pd with an open site forms. It is the plan's example of a mechanistic descriptor (Section 4.2, rule 3) |
| ligand | `vmin` | phosphine (kraken DFT) | hartree | σ-donor strength of the P lone pair. **Chosen over `homo`** (Appendix B) for two reasons: (a) Vmin is localised on the P lone pair, whereas the HOMO of biaryl phosphines (BrettPhos, tBPh-CPhos, JackiePhos) may sit on the arene or the NMe₂ groups; (b) over the 12 Shields ligands, Vmin correlates less with `vbur_min` (r = −0.49) than HOMO does (r = +0.64), so steric and electronic effects separate better |
| base | `anion_volume` | anion (computed, RDKit) | Å³ | Separates acetate from pivalate (Section 4.4). The bases form a 2 × 2 factorial, so anion and cation descriptors are orthogonal by design |
| base | `cation_radius` | cation (Shannon, CN 6) | Å | Separates K⁺ from Cs⁺ (Section 4.4) |
| solvent | `dielectric` | solvent | — | Polarity: dissolving the carboxylate salt and stabilising the polar CMD transition state |
| solvent | `kt_beta` | solvent | — | Hydrogen-bond acceptor basicity (Section 4.4); also a proxy for the solvent's donor ability towards the cation and towards Pd |

**Correlation checks (rule 4).**
- Over the catalogue classes, no chosen pair exceeds |r| = 0.8: `vbur_min`–`vmin` −0.27 over 1,558 phosphines; `dielectric`–`kt_beta` +0.49 over 27 solvents.
- **Identifiability warning:** over the **four Shields solvents**, `dielectric` and `kt_beta` correlate at **r = +0.86**, and `dielectric` with π* at +0.99. With four solvent levels (3 degrees of freedom), the two solvent slopes will be poorly separated, and the per-solvent random effect will absorb much of the solvent effect.
- I keep both, as Section 4.4 asks, with `kt_beta` unsigned. The alternative is to drop `kt_beta` and leave the rest to the solvent random effect. **That choice is for the PI** (STOP 0 question).

**Where the Shields levels sit** (catalogue z-scores):
- `vbur_min` from −0.74 (PPhMe₂) to +1.35 (tBPh-CPhos);
- `vmin` from −1.40 (GorlosPhos) to +0.50 (JackiePhos);
- anion: acetate −0.30, pivalate +1.65; cation: K⁺ +0.62, Cs⁺ +1.23;
- solvent `dielectric` from −0.28 (p-xylene) to +1.21 (DMAc); `kt_beta` from −0.58 to +0.54.

## Expected signs (process `cat` unless stated)

Signed priors use ±HalfNormal(0.75), and unsigned ones Normal(0, 0.75) (Appendix A). The signed ones are encoded in `configs/chemistry/shields_direct_arylation.yaml` under `signs`.

| Coefficient | Expected sign | Prior | Reason |
| --- | --- | --- | --- |
| `cat: ligand.vbur_min` | **+** | signed | Bulkier ligands favour the monoligated Pd(0)L/Pd(II)L with the open site that oxidative addition and CMD need (SI p. 58, refs 28–29), and they speed reductive elimination |
| Steric gate on `ligand.vbur_min` | **s = +1** (active above θ_g) | θ_g ~ Normal(0, 1), w_g ~ 0.05 + HalfNormal(0.3), in z | Small, unhindered phosphines (PPhMe₂, PPh₂Me) form bis- or tris-ligated, coordinatively saturated Pd, which has no open site. Activity should switch on above a steric threshold, not rise linearly (Section 9.2, threshold operator) |
| `cat: ligand.vmin` | − (weak) | **unsigned** | A more negative Vmin (stronger σ-donor) speeds oxidative addition of ArBr. But CMD prefers a more electrophilic Pd(II), and with an aryl bromide at 90–120 °C either step may limit turnover. The direction is not clear enough to sign |
| `cat: base.anion_volume` | **+** | signed | Pivalate is the bulkier, more basic (pKa 5.03 against 4.76) and more lipophilic carboxylate. It is the standard CMD proton shuttle, and its salts dissolve better in the less polar solvents |
| `cat: base.cation_radius` | **+** | signed | Caesium carboxylates dissolve better in organic solvents than potassium ones and form looser ion pairs, which raises the concentration of free carboxylate available for CMD |
| `cat: solvent.dielectric` | **+** | signed | A polar medium dissolves the carboxylate salts and stabilises the charge-separated CMD transition state |
| `cat: solvent.kt_beta` | open | **unsigned** | Two opposing effects: a basic solvent solvates the cation and frees the carboxylate (+), but it can also bind Pd and compete for the open site (−) |
| All `side` and `dec` slopes | open | unsigned | No defensible direction for the internal side reaction or for catalyst death from these descriptors |

**Temperature and concentration.** Arrhenius terms and orders keep the Appendix A priors (E_cat about 80 kJ mol⁻¹, n_cat about 1), centred at T_ref = 105 °C and c_ref = 0.1 M. No sign is imposed beyond positive activation energies.

## Optional structure set to `infer` (Section 8.2), with reasons

- **Ligand × anion size (matching).** Both the phosphine and the carboxylate sit on Pd in the CMD transition state, so a bulky ligand could favour the smaller acetate or exclude pivalate. Sign open.
- **Base × solvent (matching).** The solubility and ion pairing of a carboxylate salt depend on the solvent, so the base effect should be largest in the least polar solvents. Sign open.
- **Off-cycle reservoir in the base.** Excess carboxylate (3 equiv.) can hold Pd as off-cycle bis(carboxylate) or bridged species, giving a fractional or negative order in base. It is identifiable only through the four bases. Kept as `infer`.
- Activation, second-order deactivation and the loading options stay `off` (R2: loading and time are fixed in this dataset).

## Ligands outside kraken: MLIP descriptors (plan, Section 3.5, as amended by D-028)

kraken covers all 12 Shields ligands and both extended-set ligands, so **the Shields world needs no correction** and keeps `vmin`. For later ligand sets (P3.6) that include ligands missing from kraken's DFT set, the xTB route is replaced by an MLIP route (PI decision, 25 Nov 2026):

1. **Conformers:** MACE-POLAR-1-L relaxation of RDKit/MMFF conformer ensembles (`gymlab.descriptors.conformer`, ported from the PI's bo_attention_smc and cage_prediction).
2. **Sterics:** computed exactly as kraken's DFT workflow computes them (`gymlab.descriptors.sterics`): dummy Pd at 2.28 Å; morfeus buried volume (Bondi × 1.17, 3.5 Å, H excluded); Sterimol with Paton's radii. Also the cone angle about the dummy, and the MACE-POLAR-1 charge on P.
3. **Correction:** for each descriptor, a linear map from the MLIP value to kraken's value, fitted on stratified kraken ligands. R² < 0.8 marks a descriptor unreliable for mixing. Results: [mlip_correction_v0.md](mlip_correction_v0.md).
4. **Electronics:** Vmin and HOMO have no MLIP counterpart. A world with any ligand outside kraken must choose its ligand descriptors from the corrected, reliable MLIP set (PI: "not all descriptors are needed").

## Changes made to the configuration

- `ligand.descriptors`: [`vbur_min`, `vmin`] (was [`vbur_min`, `homo`]).
- `signs`: the four signed coefficients above, each with its one-line reason.
- `operators.threshold.sign`: `+`.
