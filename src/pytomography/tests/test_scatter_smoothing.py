"""SPECT scatter smoothing (get_smoothed_scatter) and its variance propagation (compute_EW_scatter):
  * angular spacing works whichever way the views turn and across 0/360 degrees
  * normalized convolution with FOV_mask preserves constants inside the mask and excludes counts outside it
  * compute_EW_scatter(..., return_scatter_variance_estimate=True) applies the exact adjoint F^T of the smoothing
    operator (both for replicate padding and for normalized convolution with FOV_mask), matching exact linearised
    variance through OSEM.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

import pytomography
from pytomography.algorithms import OSEM
from pytomography.callbacks import DataStorageCallback
from pytomography.io.SPECT import fov_mask
from pytomography.likelihoods import PoissonLogLikelihood
from pytomography.metadata.SPECT import SPECTObjectMeta, SPECTProjMeta
from pytomography.projectors.SPECT import SPECTSystemMatrix
from pytomography.utils.scatter import compute_EW_scatter, get_smoothed_scatter

SIGMAS = dict(sigma_theta=12.0, sigma_r=8.0, sigma_z=8.0)


def _smooth(scatter, angles):
    proj_meta = SPECTProjMeta((16, 12), (4.0, 4.0), list(angles), radii=[200.0] * len(angles))
    return get_smoothed_scatter(scatter.to(pytomography.device), proj_meta, **SIGMAS).cpu()


def test_smoothing_does_not_depend_on_which_way_the_views_turn():
    angles = np.arange(0, 360, 6.0)
    scatter = torch.rand(len(angles), 16, 12, generator=torch.Generator().manual_seed(0))
    increasing = _smooth(scatter, angles)
    assert (increasing - scatter).abs().max() > 0.1                       # it smooths
    decreasing = _smooth(scatter.flip(0), angles[::-1])
    assert torch.allclose(decreasing.flip(0), increasing, rtol=1e-5, atol=1e-6)
    across_zero = _smooth(scatter.roll(1, 0), np.roll(angles, 1))         # 354, 0, 6, ...
    assert torch.allclose(across_zero.roll(-1, 0), increasing, rtol=1e-5, atol=1e-6)


def _unit(n, i, shape):
    e = torch.zeros(n, device=pytomography.device)
    e[i] = 1.0
    return e.reshape(shape)


def _dense_smoothing_matrix(shape, proj_meta, **kwargs):
    n = int(np.prod(shape))
    return torch.stack([get_smoothed_scatter(_unit(n, i, shape), proj_meta, **kwargs).reshape(-1).cpu().double()
                        for i in range(n)], dim=1)


def test_fov_mask_preserves_constants_and_isolates_exterior():
    proj_meta = SPECTProjMeta((12, 12), (4.0, 4.0), [0.0, 90.0, 180.0, 270.0], radii=[150.0] * 4)
    ones = torch.ones(4, 12, 12, device=pytomography.device)
    mask = fov_mask(ones, contraction=1)
    smoothed = get_smoothed_scatter(ones, proj_meta, fwhm_theta=180.0, fwhm_r=16.0, fwhm_z=16.0, FOV_mask=mask)
    inside = mask.bool().expand_as(smoothed)
    assert torch.allclose(smoothed[inside], torch.ones_like(smoothed[inside]), rtol=1e-5, atol=1e-5)
    assert torch.equal(smoothed[~inside], torch.zeros_like(smoothed[~inside]))
    perturbed = ones.clone()
    perturbed[~inside] = 1000.0
    assert torch.allclose(
        get_smoothed_scatter(perturbed, proj_meta, fwhm_theta=180.0, fwhm_r=16.0, fwhm_z=16.0, FOV_mask=mask),
        smoothed, rtol=1e-6, atol=1e-6,
    )


@pytest.mark.parametrize('use_fov_mask', [False, True])
def test_scatter_variance_operator_matches_exact_adjoint(use_fov_mask):
    shape = (4, 5, 5)
    proj_meta = SPECTProjMeta((5, 5), (4.0, 4.0), [0.0, 90.0, 180.0, 270.0], radii=[150.0] * 4)
    gen = torch.Generator().manual_seed(1)
    p_l = torch.poisson(torch.full(shape, 15.0), generator=gen).to(pytomography.device)
    p_u = torch.poisson(torch.full(shape, 10.0), generator=gen).to(pytomography.device)
    mask = fov_mask(p_l, contraction=1) if use_fov_mask else None
    kw = dict(fwhm_theta=180.0, fwhm_r=16.0, fwhm_z=12.0)
    _, var_op = compute_EW_scatter(p_l, p_u, 10.0, 10.0, 20.0, proj_meta=proj_meta, fov_mask=mask,
                                   return_scatter_variance_estimate=True, **kw)
    F_mat = _dense_smoothing_matrix(shape, proj_meta, FOV_mask=mask, **kw)
    v = (p_l + p_u).cpu().double().reshape(-1)   # (20 / 10 * 0.5)^2 = 1 for both windows
    a = torch.randn(shape, generator=gen).to(pytomography.device)
    b = torch.randn(shape, generator=gen).to(pytomography.device)
    FTa, FTb = F_mat.T @ a.cpu().double().reshape(-1), F_mat.T @ b.cpu().double().reshape(-1)
    assert torch.allclose(var_op(a).cpu().double().reshape(-1), v * FTa ** 2, rtol=1e-5, atol=1e-5)
    # Polarization cross-term used by PGAAMultiBedSPECT.compute_uncertainty
    cross = ((var_op(a + b) - var_op(a) - var_op(b)) / 2).cpu().double().reshape(-1)
    assert torch.allclose(cross, v * FTa * FTb, rtol=1e-5, atol=1e-5)


def test_scatter_variance_adjoint_with_wide_kernel_and_singleton_axis():
    """Kernel half-width exceeding axis length (p >= L) and L == 1 along replicate-padded axes."""
    shape = (2, 3, 1)
    proj_meta = SPECTProjMeta((3, 1), (4.0, 4.0), [0.0, 180.0], radii=[150.0, 150.0])
    gen = torch.Generator().manual_seed(2)
    p_l = torch.poisson(torch.full(shape, 20.0), generator=gen).to(pytomography.device)
    c = torch.randn(shape, generator=gen).to(pytomography.device)
    _, var_op = compute_EW_scatter(p_l, None, 10.0, None, 20.0, weighting_lower=0.5, proj_meta=proj_meta,
                                   fwhm_r=24.0, fwhm_z=12.0, return_scatter_variance_estimate=True)
    FTc = _dense_smoothing_matrix(shape, proj_meta, fwhm_r=24.0, fwhm_z=12.0).T @ c.cpu().double().reshape(-1)
    assert torch.allclose(var_op(c).cpu().double().reshape(-1), p_l.cpu().double().reshape(-1) * FTc ** 2,
                          rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize('use_fov_mask', [False, True])
def test_osem_uncertainty_with_smoothed_scatter_matches_autograd(use_fov_mask):
    """End-to-end linearised variance of ROI counts in OSEM with smoothed TEW scatter vs exact autograd."""
    N, NA, DX = 6, 4, 4.0
    proj_meta = SPECTProjMeta((N, N), [DX, DX], [0.0, 90.0, 180.0, 270.0], radii=[150.0] * NA)
    H = SPECTSystemMatrix([], [], SPECTObjectMeta([DX] * 3, (N, N, N)), proj_meta)
    n_obj, n_proj = N ** 3, NA * N * N
    fwd = torch.stack([H.forward(_unit(n_obj, i, (N, N, N))).reshape(-1).cpu() for i in range(n_obj)], 1).double()
    bwd = torch.stack([H.backward(_unit(n_proj, j, (NA, N, N))).reshape(-1).cpu() for j in range(n_proj)], 1).double()

    def osem_dense(y_vec, s_vec):
        angle = torch.arange(n_proj) // (N * N)
        f = torch.ones(n_obj, dtype=torch.float64)
        for _ in range(2):
            for m in range(2):
                rows = angle % 2 == m
                Hm, HTm = fwd[rows], bwd[:, rows]
                norm = HTm.sum(dim=1)
                ratio = y_vec[rows] / (Hm @ f + s_vec[rows] + pytomography.delta)
                f = torch.clamp(f + f / (norm + pytomography.delta) * (HTm @ ratio - norm), min=0)
        return f

    gen = torch.Generator().manual_seed(3)
    roi = torch.zeros(N, N, N, dtype=torch.bool, device=pytomography.device)
    roi[1:5, 1:5, 1:5] = True
    phantom = torch.ones(N, N, N, device=pytomography.device) + 3.0 * roi.float()
    y = torch.poisson(H.forward(20.0 * phantom).cpu(), generator=gen).to(pytomography.device)
    p_l = torch.poisson(torch.full((NA, N, N), 15.0), generator=gen).to(pytomography.device)
    p_u = torch.poisson(torch.full((NA, N, N), 10.0), generator=gen).to(pytomography.device)
    mask = fov_mask(p_l, contraction=1) if use_fov_mask else None
    kw = dict(fwhm_theta=180.0, fwhm_r=12.0, fwhm_z=12.0)
    s, var_op = compute_EW_scatter(p_l, p_u, 10.0, 10.0, 20.0, proj_meta=proj_meta, fov_mask=mask,
                                   return_scatter_variance_estimate=True, **kw)
    lik = PoissonLogLikelihood(H, y, additive_term=s, additive_term_variance_estimate=var_op)
    alg = OSEM(lik)
    cb = DataStorageCallback(lik, alg.object_prediction.clone())
    alg(2, 2, callback=cb)
    u_phot = alg.compute_uncertainty(roi, cb, include_additive_term=False)
    u_tot = alg.compute_uncertainty(roi, cb, include_additive_term=True)

    F_mat = _dense_smoothing_matrix((NA, N, N), proj_meta, FOV_mask=mask, **kw)
    y_var = y.cpu().double().reshape(-1).clone().requires_grad_(True)
    pl_var = p_l.cpu().double().reshape(-1).clone().requires_grad_(True)
    pu_var = p_u.cpu().double().reshape(-1).clone().requires_grad_(True)
    counts = (osem_dense(y_var, F_mat @ ((0.5 * pl_var / 10.0 + 0.5 * pu_var / 10.0) * 20.0))
              * roi.cpu().double().reshape(-1)).sum()
    counts.backward()
    var_phot_ref = (y.cpu().double().reshape(-1) * y_var.grad ** 2).sum().item()
    var_scat_ref = (p_l.cpu().double().reshape(-1) * pl_var.grad ** 2
                    + p_u.cpu().double().reshape(-1) * pu_var.grad ** 2).sum().item()
    assert u_tot ** 2 - u_phot ** 2 == pytest.approx(var_scat_ref, rel=1e-3)
    assert u_tot == pytest.approx(np.sqrt(var_phot_ref + var_scat_ref), rel=1e-3)
