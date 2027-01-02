"""Linear attenuation coefficients from NIST's tables: lead and tungsten, whose K edge (88.0 and 69.5 keV) lies inside
the 50 to 550 keV that the other materials are fitted over, follow their tables on both sides of it (#484)."""
from __future__ import annotations

import os

import numpy as np
import pytest

from pytomography.io import SPECT, _hu
from pytomography.utils import get_mu_from_spectrum_interp

# keV: cm²/g, copied from NIST's tables (the edge itself has two values, so the energies next to it are tested below)
LEAD = {60: 5.021, 80: 2.419, 100: 5.549, 150: 2.014, 200: 0.9985, 300: 0.4031, 400: 0.2323, 500: 0.1614, 600: 0.1248}
TUNGSTEN = {60: 3.713, 80: 7.810, 100: 4.438, 150: 1.581, 200: 0.7844, 300: 0.3238, 400: 0.1925, 500: 0.1378,
            600: 0.1093}


def _mu(material, energy):
    return get_mu_from_spectrum_interp(os.path.join(_hu._NIST, f"{material}.csv"), energy)


@pytest.mark.parametrize("material, density, table", [("lead", 11.35, LEAD), ("tungsten", 19.30, TUNGSTEN)])
def test_lead_and_tungsten_follow_their_tables(material, density, table):
    energy = np.array(list(table), dtype=float)
    expected = density * np.array(list(table.values()))                       # 1/cm
    np.testing.assert_allclose(_mu(material, energy), expected, rtol=1e-6)
    np.testing.assert_allclose(_hu.nist_mu(material, energy), expected / 10, rtol=1e-6)      # 1/mm
    assert float(_mu(material, 200.0)) == pytest.approx(density * table[200])


@pytest.mark.parametrize("material, edge, below, above", [("lead", 88.0045, 1.910 * 11.35, 7.683 * 11.35),
                                                          ("tungsten", 69.525, 2.552 * 19.30, 11.23 * 19.30)])
def test_the_k_edge_is_a_jump(material, edge, below, above):
    assert float(_mu(material, edge - 1e-3)) == pytest.approx(below, rel=1e-3)
    assert float(_mu(material, edge + 1e-3)) == pytest.approx(above, rel=1e-3)
    assert float(_mu(material, edge)) == pytest.approx(above, rel=1e-6)
    mu = _mu(material, np.arange(50, 600.5, 0.5))                             # one rise, at the edge
    assert np.sum(np.diff(mu) > 0) == 1


def test_between_the_rows():
    """Log-log between two rows, in an array as for a single energy, and finite at the 0 keV of a spectrum's first bin."""
    w = np.log(120 / 100) / np.log(150 / 100)
    expected = 19.30 * TUNGSTEN[100] ** (1 - w) * TUNGSTEN[150] ** w
    assert float(_mu("tungsten", 120.0)) == pytest.approx(expected, rel=1e-6)
    mu = _mu("tungsten", np.arange(0, 600, 1.0))
    assert np.all(np.isfinite(mu)) and mu[120] == pytest.approx(expected, rel=1e-6)


def test_collimator_psf_uses_the_table():
    """SY-HE at I-131's 364.5 keV: the slope is D / (L - 2 / mu), with lead's mu between NIST's 300 and 400 keV."""
    w = np.log(364.5 / 300) / np.log(400 / 300)
    mu = 11.35 * LEAD[300] ** (1 - w) * LEAD[400] ** w / 10                   # 1/mm
    slope = SPECT.collimator_psf("SY-HE", 364.5).sigma_fit_params[0]
    assert slope * 2 * np.sqrt(2 * np.log(2)) == pytest.approx(4.0 / (59.7 - 2 / mu), rel=1e-6)
