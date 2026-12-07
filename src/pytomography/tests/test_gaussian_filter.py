"""GaussianFilter handles zero-FWHM axes without NaN, accepts any 3-element sequence, and rejects negative FWHM."""
from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch

import pytomography
from pytomography.metadata import ObjectMeta
from pytomography.metadata.SPECT import SPECTObjectMeta, SPECTProjMeta
from pytomography.transforms.shared import GaussianFilter

OBJECT_META = ObjectMeta(dr=(4.0, 4.0, 4.0), shape=(12, 10, 8))


def test_zero_fwhm_is_identity():
    x = torch.rand(OBJECT_META.shape, generator=torch.Generator().manual_seed(0)).to(pytomography.device)
    filt = GaussianFilter(0.0)
    filt.configure(OBJECT_META, None)
    out = filt.forward(x)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, x)


def test_partial_zero_fwhm_blurs_only_positive_axes():
    # Impulse at a single z slice: with fwhm=[8.0, 8.0, 0.0], smoothing must stay inside z=4 with no NaNs.
    x = torch.zeros(OBJECT_META.shape, device=pytomography.device, dtype=pytomography.dtype)
    x[6, 5, 4] = 1.0
    filt = GaussianFilter([8.0, 8.0, 0.0])
    filt.configure(OBJECT_META, None)
    out = filt.forward(x)
    assert torch.isfinite(out).all()
    assert out[:, :, 4].sum().item() == pytest.approx(1.0, rel=1e-4)
    assert out[:, :, 3].abs().max().item() == 0.0
    assert out[:, :, 5].abs().max().item() == 0.0
    # Must match a 2D blur of slice 4 (positive axes spread energy beyond the center pixel).
    assert out[6, 5, 4].item() < 0.9


def test_tuple_and_array_fwhm_match_list():
    x = torch.rand(OBJECT_META.shape, generator=torch.Generator().manual_seed(1)).to(pytomography.device)
    f_list = GaussianFilter([6.0, 8.0, 0.0])
    f_tuple = GaussianFilter((6.0, 8.0, 0.0))
    f_array = GaussianFilter(np.array([6.0, 8.0, 0.0]))
    for filt in (f_list, f_tuple, f_array):
        filt.configure(OBJECT_META, None)
    torch.testing.assert_close(f_tuple.forward(x), f_list.forward(x))
    torch.testing.assert_close(f_array.forward(x), f_list.forward(x))


def test_spect_zero_fwhm_axis_does_not_trigger_cm_warning():
    spect_meta = SPECTObjectMeta((4.0, 4.0, 4.0), (12, 12, 8))
    proj_meta = SPECTProjMeta((12, 8), (4.0, 4.0), np.array([0.0]), radii=np.array([200.0]))
    filt = GaussianFilter([10.0, 10.0, 0.0])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        filt.configure(spect_meta, proj_meta)
    assert not caught


def test_negative_or_wrong_length_fwhm_raises():
    with pytest.raises(ValueError, match="non-negative"):
        GaussianFilter(-1.0)
    with pytest.raises(ValueError, match="non-negative"):
        GaussianFilter([4.0, -2.0, 0.0])
    with pytest.raises(ValueError, match="3 values"):
        GaussianFilter([4.0, 4.0])
