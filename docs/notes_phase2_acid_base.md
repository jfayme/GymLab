# Notes for P2.2: acid–base constants of the formulation world

Collected on 26 November 2026 while P2.1 (latent-state solvers) was built. These values are not yet in a priors file. P2.2 records the final priors with reasons (Appendix A: pKa ~ Normal(table value, 0.3)).

## L-cysteine (fully protonated form H₃Cys⁺, charge +1)

Sources disagree by up to 0.5 pK units, more than Appendix A's prior sd of 0.3:

| Group | Value set A | Value set B | Notes |
| --- | --- | --- | --- |
| carboxyl | 1.71 | 1.96 | A: Wikipedia, "Cysteine" (conjugate acid). B: amino-acid table at 25 °C, reproduced in PMC9523718 (Table 1) |
| thiol | 8.33 | 8.18 | as above |
| ammonium | 10.78 | 10.28 | as above |

The thiol and ammonium protons are microscopically coupled (Coates, Marsden and Rigg, *Trans. Faraday Soc.* 65, 3032 (1969): specific ionisation constants), so the macroscopic pKa₂ and pKa₃ depend on the convention. The thiolate, which matters for the sacrificial-donor role, is a microspecies fraction, not a macroscopic one.

**Proposal for P2.2:** use set B (25 °C table) as the prior means, and widen the sd to 0.4 for pKa₂ and pKa₃ to cover set A. Record the thiolate fraction as the active donor fraction (speciation operator). This choice is for the PI.

## Silicic acid (from sodium disilicate, Na₂Si₂O₅ → 2 Na⁺ + 2 Si(OH)₄ − 2 H⁺)

| Constant | Values found | Notes |
| --- | --- | --- |
| pKa₁ | 9.84 (Wikipedia, "Silicic acid", 25 °C); 9.93 (EngineeringToolbox table, 25 °C); 9.8 (20 °C, patent literature) | consistent within 0.1 |
| pKa₂ | 13.2 (Wikipedia; described as calculated); 11.83 (EngineeringToolbox, 25 °C); 11.8 (20 °C) | disagree by 1.4 |

**Proposal for P2.2:** pKa₁ ~ Normal(9.84, 0.3). For pKa₂, use Normal(12.5, 0.7), centred between the two values and wide enough to cover both, and flag it in the card. Above pH 12, silicate speciation in a 5 mL vial with up to 1 M NaOH stock matters little for the charge balance next to OH⁻ itself. Oligomerisation of silicate at these concentrations is ignored (stated as a limitation).

## Water

pKw = 14.00 at 25 °C. Activity corrections at the ionic strengths of the design (up to about 3 M NaCl stock × 5/5 mL) are not applied in P2.1. Whether to add a Davies correction is for P2.2, once the ionic-strength range of the BB designs is known.
