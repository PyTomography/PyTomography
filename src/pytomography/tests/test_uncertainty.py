"""Linearised uncertainty propagation (LinearPreconditionedGradientAscentAlgorithm.compute_uncertainty)
for BSREM, RBIEM, OSEM, clamped updates, non-symmetric priors, zero-expected projection bins, and
post-reconstruction filters, checked against exact PyTorch autograd through dense reconstructions.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

import pytomography
from pytomography.algorithms import BSREM, OSEM, RBIEM
from pytomography.callbacks import DataStorageCallback
from pytomography.likelihoods import PoissonLogLikelihood
from pytomography.metadata.SPECT import SPECTObjectMeta, SPECTProjMeta
from pytomography.priors import (
    LogCoshPrior,
    NearestNeighbourPrior,
    QuadraticPrior,
    RelativeDifferencePrior,
    TopNAnatomyNeighbourWeight,
)
from pytomography.projectors.SPECT import SPECTSystemMatrix
from pytomography.transforms import Transform
from pytomography.transforms.shared import GaussianFilter
from pytomography.utils import get_object_nearest_neighbour

N, NA = 6, 4
DEV = pytomography.device


@pytest.fixture(scope='module')
def tiny_system():
    om = SPECTObjectMeta([4.0] * 3, (N, N, N))
    pm = SPECTProjMeta((N, N), [4.0, 4.0], [0.0, 90.0, 180.0, 270.0], radii=[150.0] * NA)
    H = SPECTSystemMatrix([], [], om, pm)
    n_obj, n_proj = N ** 3, NA * N * N

    def unit(n, i, sh):
        e = torch.zeros(n, device=DEV)
        e[i] = 1.0
        return e.reshape(sh)

    Hf = torch.stack([H.forward(unit(n_obj, i, (N, N, N))).reshape(-1).cpu() for i in range(n_obj)], 1).double()
    Hb = torch.stack([H.backward(unit(n_proj, j, (NA, N, N))).reshape(-1).cpu() for j in range(n_proj)], 1).double()
    truth = torch.zeros(N, N, N, device=DEV)
    truth[1:5, 1:5, 1:5] = 10.0
    y = (torch.poisson(H.forward(truth).cpu(), generator=torch.Generator().manual_seed(7)) + 1.0).to(DEV)
    s = torch.full_like(y, 1.5)
    mask = torch.zeros(N, N, N, dtype=torch.bool, device=DEV)
    mask[1:5, 1:5, 1:5] = True
    return om, pm, H, Hf, Hb, y, s, mask


def _euclid(c):
    return 1.0 / np.sqrt(c[0] ** 2 + c[1] ** 2 + c[2] ** 2)


def _rdp_grad_diff(f3, beta, gamma, delta, beta_scale, weight_fn=_euclid, fov=None, filt=None):
    out = torch.zeros_like(f3)
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            for k in (-1, 0, 1):
                if i == 0 and j == 0 and k == 0:
                    continue
                w = weight_fn((i, j, k))
                if torch.is_tensor(w):
                    w = w.cpu().double()
                fs = get_object_nearest_neighbour(f3, (i, j, k))
                diff = f3 - fs
                denom = f3 + fs + gamma * torch.abs(diff) + delta
                out = out + (diff * (gamma * torch.abs(diff) + 3 * fs + f3 + 2 * delta) / (denom ** 2)) * w
    if filt is not None:
        out = filt(out)
    if fov is not None:
        out = out * fov
    return beta * beta_scale * out


def _quad_grad_diff(f3, beta, delta, beta_scale):
    out = torch.zeros_like(f3)
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            for k in (-1, 0, 1):
                if i == 0 and j == 0 and k == 0:
                    continue
                out = out + ((f3 - get_object_nearest_neighbour(f3, (i, j, k))) / delta) * _euclid((i, j, k))
    return beta * beta_scale * out


def _logcosh_grad_diff(f3, beta, delta, beta_scale):
    out = torch.zeros_like(f3)
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            for k in (-1, 0, 1):
                if i == 0 and j == 0 and k == 0:
                    continue
                out = out + torch.tanh((f3 - get_object_nearest_neighbour(f3, (i, j, k))) / delta) * _euclid((i, j, k))
    return beta * beta_scale * out


def _gf_double(gf, x3):
    out = x3
    for i in (0, 1, 2):
        out = out.swapaxes(i, 2)
        sh = out.shape
        out = torch.nn.functional.conv1d(
            out.reshape(-1, 1, sh[-1]), gf.kernels[i].cpu().double(), padding='same'
        ).reshape(sh).swapaxes(i, 2)
    return out


def _autograd_uncertainty(
    Hf,
    Hb,
    y_in,
    mask_in,
    *,
    mode: str,
    n_iters: int = 2,
    n_subsets: int = 2,
    relax_fn=lambda _: 1.0,
    floor: float = 0.0,
    prior_fn=None,
    object_initial=None,
    s_in=None,
    s_var_scale: float | None = None,
    post_filter_fn=None,
):
    n_proj, n_obj = Hf.shape
    ang = torch.arange(n_proj) // (N * N)
    yv = y_in.cpu().double().reshape(-1).clone().requires_grad_(True)
    sv = None if s_in is None else s_in.cpu().double().reshape(-1).clone().requires_grad_(True)
    f = torch.ones(n_obj, dtype=torch.float64) if object_initial is None else object_initial.cpu().double().reshape(-1).clone()
    norm_all = Hb.sum(dim=1)
    for it in range(n_iters):
        for m in range(n_subsets):
            rows = (ang % n_subsets == m) if n_subsets > 1 else torch.ones(n_proj, dtype=torch.bool)
            Hm, HTm = Hf[rows], Hb[:, rows]
            norm_m = HTm.sum(dim=1)
            fp = Hm @ f + (0.0 if sv is None else sv[rows])
            ratio = torch.where(fp < pytomography.delta, torch.ones_like(fp), yv[rows] / (fp + pytomography.delta))
            l_grad = HTm @ ratio - norm_m
            w_sub = float(rows.sum().item()) / n_proj
            p_grad = 0.0 if prior_fn is None else prior_fn(f.reshape(N, N, N), w_sub).reshape(-1)
            if mode == 'OSEM':
                precond = f / (norm_m + pytomography.delta)
            elif mode == 'RBIEM':
                rm = torch.max(norm_m / (norm_all + pytomography.delta))
                precond = f / (norm_all * rm + pytomography.delta)
            elif mode == 'BSREM':
                precond = f * (relax_fn(it) / (w_sub * norm_all + pytomography.delta))
            else:
                raise ValueError(mode)
            f = torch.clamp(f + precond * (l_grad - p_grad), min=floor)
    img = f.reshape(N, N, N)
    if post_filter_fn is not None:
        img = post_filter_fn(img)
    S = (img * mask_in.cpu().double()).sum()
    S.backward()
    var = (y_in.cpu().double().reshape(-1) * yv.grad ** 2).sum().item()
    if sv is not None and s_var_scale is not None:
        var += (s_var_scale * s_in.cpu().double().reshape(-1) * sv.grad ** 2).sum().item()
    return float(np.sqrt(var))


def test_bsrem_diminishing_relaxation_and_additive_uncertainty(tiny_system):
    _, _, H, Hf, Hb, y, s, mask = tiny_system
    relax = lambda n: 1.0 / (1.0 + 0.2 * n)
    var_op = lambda x: x * (0.25 * s) * x
    lik = PoissonLogLikelihood(H, y, additive_term=s, additive_term_variance_estimate=var_op)
    bsrem = BSREM(lik, prior=RelativeDifferencePrior(beta=0.05, gamma=2.0), relaxation_sequence=relax)
    cb = DataStorageCallback(lik, bsrem.object_prediction.clone())
    bsrem(n_iters=2, n_subsets=2, callback=cb)

    got = bsrem.compute_uncertainty(mask, cb, include_additive_term=True)
    ref = _autograd_uncertainty(
        Hf, Hb, y, mask, mode='BSREM', n_iters=2, n_subsets=2, relax_fn=relax, floor=1e-4,
        prior_fn=lambda f3, w: _rdp_grad_diff(f3, 0.05, 2.0, pytomography.delta, w),
        s_in=s, s_var_scale=0.25,
    )
    assert got == pytest.approx(ref, rel=1e-3)


def test_rbiem_compute_uncertainty_matches_autograd(tiny_system):
    _, _, H, Hf, Hb, y, _, mask = tiny_system
    lik = PoissonLogLikelihood(H, y)
    rbiem = RBIEM(lik)
    cb = DataStorageCallback(lik, rbiem.object_prediction.clone())
    rbiem(n_iters=2, n_subsets=2, callback=cb)

    got = rbiem.compute_uncertainty(mask, cb)
    ref = _autograd_uncertainty(Hf, Hb, y, mask, mode='RBIEM', n_iters=2, n_subsets=2, floor=0.0)
    assert got == pytest.approx(ref, rel=1e-3)


def test_bsrem_clamped_voxels_match_autograd(tiny_system):
    """When updates hit addition_after_iteration, clamped voxels contribute zero derivative."""
    _, _, H, Hf, Hb, y, _, mask = tiny_system
    lik = PoissonLogLikelihood(H, y)
    bsrem = BSREM(lik, prior=RelativeDifferencePrior(beta=5.0, gamma=2.0), relaxation_sequence=lambda _: 1.0,
                  addition_after_iteration=1e-2)
    cb = DataStorageCallback(lik, bsrem.object_prediction.clone())
    bsrem(n_iters=3, n_subsets=2, callback=cb)

    got = bsrem.compute_uncertainty(mask, cb)
    ref = _autograd_uncertainty(
        Hf, Hb, y, mask, mode='BSREM', n_iters=3, n_subsets=2, relax_fn=lambda _: 1.0, floor=1e-2,
        prior_fn=lambda f3, w: _rdp_grad_diff(f3, 5.0, 2.0, pytomography.delta, w),
    )
    assert got == pytest.approx(ref, rel=1e-3)


def test_bsrem_nonsymmetric_prior_matches_autograd(tiny_system):
    """TopNAnatomyNeighbourWeight, non-uniform FOV_scale and obj2obj_transforms require the exact Jacobian transpose."""
    om, _, H, Hf, Hb, y, _, mask = tiny_system
    anat = torch.rand(N, N, N, generator=torch.Generator().manual_seed(7)).to(DEV)
    topn = TopNAnatomyNeighbourWeight(anat, N_neighbours=6)
    fov = torch.linspace(0.2, 1.0, N).reshape(1, 1, N).expand(N, N, N).clone().to(DEV)
    gf = GaussianFilter(8.0)
    prior = RelativeDifferencePrior(beta=0.2, gamma=2.0, weight=topn, obj2obj_transforms=[gf])

    lik = PoissonLogLikelihood(H, y)
    bsrem = BSREM(lik, prior=prior, relaxation_sequence=lambda _: 0.5, addition_after_iteration=1e-4)
    bsrem.prior.set_FOV_scale(fov)
    cb = DataStorageCallback(lik, bsrem.object_prediction.clone())
    bsrem(n_iters=2, n_subsets=2, callback=cb)

    got = bsrem.compute_uncertainty(mask, cb)
    ref = _autograd_uncertainty(
        Hf, Hb, y, mask, mode='BSREM', n_iters=2, n_subsets=2, relax_fn=lambda _: 0.5, floor=1e-4,
        prior_fn=lambda f3, w: _rdp_grad_diff(
            f3, 0.2, 2.0, pytomography.delta, w, weight_fn=topn, fov=fov.cpu().double(),
            filt=lambda z: _gf_double(gf, z),
        ),
    )
    assert got == pytest.approx(ref, rel=1e-3)


@pytest.mark.parametrize('prior_cls, grad_fn', [
    (QuadraticPrior, lambda f3, w: _quad_grad_diff(f3, 0.05, 1.0, w)),
    (LogCoshPrior, lambda f3, w: _logcosh_grad_diff(f3, 0.05, 1.0, w)),
], ids=['quadratic', 'logcosh'])
def test_bsrem_quadratic_and_logcosh_prior_uncertainty(tiny_system, prior_cls, grad_fn):
    _, _, H, Hf, Hb, y, _, mask = tiny_system
    lik = PoissonLogLikelihood(H, y)
    bsrem = BSREM(lik, prior=prior_cls(beta=0.05), relaxation_sequence=lambda _: 0.5)
    cb = DataStorageCallback(lik, bsrem.object_prediction.clone())
    bsrem(n_iters=2, n_subsets=2, callback=cb)

    got = bsrem.compute_uncertainty(mask, cb)
    ref = _autograd_uncertainty(
        Hf, Hb, y, mask, mode='BSREM', n_iters=2, n_subsets=2, relax_fn=lambda _: 0.5, floor=1e-4, prior_fn=grad_fn
    )
    assert got == pytest.approx(ref, rel=1e-3)


def test_incomplete_prior_subclass_still_raises_not_implemented(tiny_system):
    om = tiny_system[0]

    class _FirstOrderOnlyPrior(NearestNeighbourPrior):
        def phi1(self, fr, fs):
            return fr - fs

    p = _FirstOrderOnlyPrior(beta=0.1)
    p.set_object_meta(om)
    p.set_object(torch.ones(N, N, N, device=DEV))
    p.set_beta_scale(1.0)
    with pytest.raises(NotImplementedError):
        p(derivative_order=2)


def test_osem_zero_expected_bins_and_additive_second_derivatives(tiny_system):
    """Bins with FP < delta contribute zero to uncertainty; default second derivatives include additive_term."""
    _, _, H, Hf, Hb, y, s, _ = tiny_system
    obj_tiny = torch.full((N, N, N), 1e-12, device=DEV)
    obj_tiny[2:4, 2:4, 2:4] = 10.0
    y_tiny = H.forward(obj_tiny).clone()
    y_tiny[y_tiny < 1e-10] = 5.0
    lik = PoissonLogLikelihood(H, y_tiny)
    osem = OSEM(lik, object_initial=obj_tiny.clone())
    cb = DataStorageCallback(lik, osem.object_prediction.clone())
    osem(n_iters=2, n_subsets=1, callback=cb)
    mask_all = torch.ones(N, N, N, dtype=torch.bool, device=DEV)

    got = osem.compute_uncertainty(mask_all, cb)
    ref = _autograd_uncertainty(
        Hf, Hb, y_tiny, mask_all, mode='OSEM', n_iters=2, n_subsets=1, floor=0.0, object_initial=obj_tiny
    )
    assert got == pytest.approx(ref, rel=1e-3)

    # Without precomputed_forward_projection, second derivatives use Hf + s (matching the precomputed path)
    lik_s = PoissonLogLikelihood(H, y, additive_term=s)
    obj = torch.ones(N, N, N, device=DEV)
    v = torch.rand(N, N, N, generator=torch.Generator().manual_seed(11)).to(DEV)
    fp_s = H.forward(obj) + s
    for fn in (lik_s.compute_gradient_ff, lik_s.compute_gradient_gf, lik_s.compute_gradient_sf):
        torch.testing.assert_close(fn(obj)(v), fn(obj, precomputed_forward_projection=fp_s)(v))


def test_post_recon_filter_boolean_mask_and_asymmetric_adjoint(tiny_system):
    om, _, H, Hf, Hb, y, _, mask = tiny_system
    gf = GaussianFilter(8.0)
    gf.configure(om, None)
    lik = PoissonLogLikelihood(H, y)
    osem = OSEM(lik)
    cb = DataStorageCallback(lik, osem.object_prediction.clone())
    osem(n_iters=1, n_subsets=2, callback=cb)

    got, got_pct = osem.compute_uncertainty(mask, cb, return_pct=True, post_recon_filter=gf)
    ref = _autograd_uncertainty(
        Hf, Hb, y, mask, mode='OSEM', n_iters=1, n_subsets=2, floor=0.0,
        post_filter_fn=lambda img: _gf_double(gf, img),
    )
    assert got == pytest.approx(ref, rel=1e-3)
    assert got_pct > 0.0

    # Asymmetric linear transform: forward shifts x -> x + 0.3 * shift(x), backward is exact transpose
    class _AsymmetricFilter(Transform):
        def forward(self, x):
            out = x.clone()
            out[1:] = out[1:] + 0.3 * x[:-1]
            return out

        def backward(self, x):
            out = x.clone()
            out[:-1] = out[:-1] + 0.3 * x[1:]
            return out

    af = _AsymmetricFilter()
    got_a = osem.compute_uncertainty(mask, cb, post_recon_filter=af)
    ref_a = _autograd_uncertainty(
        Hf, Hb, y, mask, mode='OSEM', n_iters=1, n_subsets=2, floor=0.0,
        post_filter_fn=lambda img: torch.cat([img[:1], img[1:] + 0.3 * img[:-1]], dim=0),
    )
    assert got_a == pytest.approx(ref_a, rel=1e-3)
