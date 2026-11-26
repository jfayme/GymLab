"""HypBO data handling (P2.2): batches, the D-019 drop, the fixed test tier, vial units."""

from __future__ import annotations

import numpy as np
import pytest

from gymlab.data.hypbo import DROPPED_SC_INDEX, build, molar_mass, vial_concentrations

pytest.importorskip("rdkit")


def test_batches_split_and_dropped_row() -> None:
    bb, sc = build()
    assert len(bb) == 677 and len(sc) == 431
    assert DROPPED_SC_INDEX not in sc.index
    assert (bb["tier"] == "test").sum() == 70 and set(bb["tier"]) == {"test", "pool"}
    assert set(bb["batch"]) == {"BB"} and set(sc["batch"]) == {"SC"}


def test_vial_concentrations_by_hand() -> None:
    bb, _ = build()
    v = vial_concentrations(bb.iloc[:1].assign(naoh=1.0, nacl=0.5, l_cysteine=0.5, p10=5.0))
    assert np.isclose(v["naoh_M"].iloc[0], 1.0 * 1.0 / 5.0)  # 1 mL of 1 M in 5 mL
    assert np.isclose(v["nacl_M"].iloc[0], 0.5 * 3.0 / 5.0)
    assert np.isclose(v["l_cysteine_M"].iloc[0], 0.5 * 100.0 / 5.0 / 121.16, rtol=1e-4)
    assert np.isclose(v["p10_gL"].iloc[0], 1.0)  # 5 mg in 5 mL
    assert abs(molar_mass("sds") - 288.38) < 0.05 and abs(molar_mass("acid_red_87") - 691.85) < 0.05
