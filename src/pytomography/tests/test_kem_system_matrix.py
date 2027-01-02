"""KEMSystemMatrix (#228): its subsets are those of the system matrix it wraps, and so is get_weighting_subset (the
share of the projections in a subset, which scales a prior's beta and BSREM's step). It was aliased to
get_projection_subset, so a prior, BSREM or OSMAPOSL on a KEM system matrix raised a TypeError (one argument for two).
KEMTransform.backward applies the exact transpose K^T, so KEMSystemMatrix satisfies SystemMatrixContract."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from contracts import SystemMatrixContract

import pytomography
from pytomography.algorithms import BSREM, CGLS, OSEM, OSMAPOSL
from pytomography.likelihoods import NegativeMSELikelihood, PoissonLogLikelihood
from pytomography.metadata import ObjectMeta
from pytomography.metadata.SPECT import SPECTObjectMeta, SPECTProjMeta
from pytomography.priors import RelativeDifferencePrior
from pytomography.projectors.SPECT import SPECTSystemMatrix
from pytomography.projectors.shared import KEMSystemMatrix
from pytomography.transforms.shared import KEMTransform

SHAPE = (16, 16, 8)
N_ANGLES = 12


def _system_matrices():
    object_meta = SPECTObjectMeta((4.0, 4.0, 4.0), SHAPE)
    proj_meta = SPECTProjMeta(SHAPE[1:], (4.0, 4.0), list(np.linspace(0, 360, N_ANGLES, endpoint=False)),
                              radii=[150.0] * N_ANGLES)
    system_matrix = SPECTSystemMatrix([], [], object_meta, proj_meta)
    support = torch.rand(SHAPE, generator=torch.Generator().manual_seed(0))
    return system_matrix, KEMSystemMatrix(system_matrix, KEMTransform([support], size=3))


def _step_support(shape, seed=0):
    gen = torch.Generator().manual_seed(seed)
    support = torch.zeros(shape)
    s0, s1, s2 = (slice(n // 4, max(n // 4 + 1, 3 * n // 4)) for n in shape)
    support[s0, s1, s2] = 10.0
    support += 0.2 * torch.rand(shape, generator=gen)
    return support


class TestKEMSystemMatrix(SystemMatrixContract):
    n_subsets = 3
    adjoint_rtol = 1e-5

    def make(self):
        shape = (10, 10, 6)
        object_meta = SPECTObjectMeta((4.0, 4.0, 4.0), shape)
        proj_meta = SPECTProjMeta(shape[1:], (4.0, 4.0), list(np.linspace(0, 360, 12, endpoint=False)),
                                  radii=[150.0] * 12)
        base = SPECTSystemMatrix([], [], object_meta, proj_meta)
        support = _step_support(shape, seed=0)
        kt = KEMTransform([support], support_kernels_params=[[1.0]], distance_kernel_params=[10.0], size=5, top_N=15)
        gen = torch.Generator().manual_seed(2)
        f = torch.randn(shape, generator=gen).to(pytomography.device)
        g = torch.randn(12, *shape[1:], generator=gen).to(pytomography.device)
        return KEMSystemMatrix(base, kt), f, g


@pytest.mark.parametrize('top_N', [None, 10])
@pytest.mark.parametrize('shape, size', [((6, 5, 4), 3), ((5, 4, 2), 5)])
def test_kem_transform_backward_matches_explicit_dense_transpose(top_N, shape, size):
    """Compare KEMTransform.backward against K^T built column-by-column from KEMTransform.forward."""
    om = ObjectMeta(dr=(4.0, 3.0, 5.0), shape=shape)
    support = _step_support(shape, seed=0)
    kt = KEMTransform([support], support_kernels_params=[[1.0]], distance_kernel_params=[10.0], size=size, top_N=top_N)
    kt.configure(om, None)

    n = int(np.prod(shape))
    cols = []
    for idx in range(n):
        e = torch.zeros(n, dtype=pytomography.dtype, device=pytomography.device)
        e[idx] = 1.0
        cols.append(kt.forward(e.reshape(shape)).cpu().double().reshape(-1))
    K = torch.stack(cols, dim=1)

    y = torch.randn(shape, generator=torch.Generator().manual_seed(3), dtype=pytomography.dtype).to(pytomography.device)
    expected = (K.T @ y.cpu().double().reshape(-1)).reshape(shape)
    actual = kt.backward(y).cpu().double()
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_kem_transform_double_precision_adjoint():
    if torch.device(pytomography.device).type == 'mps':
        pytest.skip('Apple MPS does not support float64')
    shape = (6, 5, 4)
    om = ObjectMeta(dr=(4.0, 4.0, 4.0), shape=shape)
    support = _step_support(shape, seed=1)
    kt = KEMTransform([support], support_kernels_params=[[1.0]], distance_kernel_params=[10.0], size=5, top_N=15)
    kt.configure(om, None)
    gen = torch.Generator().manual_seed(4)
    x = torch.randn(shape, generator=gen, dtype=torch.float64).to(pytomography.device)
    y = torch.randn(shape, generator=gen, dtype=torch.float64).to(pytomography.device)
    lhs = (kt.forward(x) * y).sum().item()
    rhs = (x * kt.backward(y)).sum().item()
    assert abs(lhs - rhs) <= 1e-13 * max(abs(lhs), 1.0)


def test_cgls_converges_on_kem_system_matrix():
    shape = (10, 10, 6)
    om = SPECTObjectMeta((4.0, 4.0, 4.0), shape)
    pm = SPECTProjMeta((10, 6), (4.0, 4.0), np.linspace(0, 360, 12, endpoint=False), radii=[150.0] * 12)
    base = SPECTSystemMatrix([], [], om, pm)
    support = _step_support(shape, seed=0)
    kt = KEMTransform([support], support_kernels_params=[[1.0]], distance_kernel_params=[10.0], size=5, top_N=15)
    kem_sm = KEMSystemMatrix(base, kt)
    truth = torch.zeros(shape, device=pytomography.device)
    truth[3:7, 3:7, 1:5] = 20.0
    truth[1:3, 1:3, 1:5] = 2.0
    proj = kem_sm.forward(truth)
    cgls = CGLS(NegativeMSELikelihood(kem_sm, proj))
    cgls(n_iters=30, rtol=1e-6)
    assert cgls.normal_residual_norms[-1] < 1e-3 * cgls.normal_residual_norms[0]


def test_mlem_monotonically_increases_poisson_log_likelihood_with_kem():
    shape = (10, 10, 6)
    om = SPECTObjectMeta((4.0, 4.0, 4.0), shape)
    pm = SPECTProjMeta((10, 6), (4.0, 4.0), np.linspace(0, 360, 12, endpoint=False), radii=[150.0] * 12)
    base = SPECTSystemMatrix([], [], om, pm)
    support = _step_support(shape, seed=0)
    kt = KEMTransform([support], support_kernels_params=[[1.0]], distance_kernel_params=[10.0], size=5, top_N=15)
    kem_sm = KEMSystemMatrix(base, kt)
    truth = torch.zeros(shape, device=pytomography.device)
    truth[3:7, 3:7, 1:5] = 20.0
    truth[1:3, 1:3, 1:5] = 2.0
    proj = (torch.poisson(kem_sm.forward(truth).cpu(), generator=torch.Generator().manual_seed(3)) + 0.01).to(
        pytomography.device
    )
    osem = OSEM(PoissonLogLikelihood(kem_sm, proj))
    prev_ll = -float('inf')
    for _ in range(20):
        alpha = osem(n_iters=1, n_subsets=1)
        fp = kem_sm.forward(alpha)
        ll = (proj * torch.log(fp + 1e-12) - fp).sum().item()
        assert ll >= prev_ll - 1e-4
        prev_ll = ll


def test_subsets_and_weights_are_those_of_the_wrapped_system_matrix():
    system_matrix, kem = _system_matrices()
    kem.set_n_subsets(4)
    for subset_idx in (None, 0, 3):
        assert kem.get_weighting_subset(subset_idx) == system_matrix.get_weighting_subset(subset_idx)
    assert kem.get_weighting_subset(1) == pytest.approx(3 / N_ANGLES)
    assert all(torch.equal(a, b) for a, b in zip(kem.subset_indices_array, system_matrix.subset_indices_array))
    projections = torch.rand(N_ANGLES, *SHAPE[1:]).to(pytomography.device)
    assert torch.equal(kem.get_projection_subset(projections, 2), system_matrix.get_projection_subset(projections, 2))


@pytest.mark.parametrize('algorithm', [BSREM, OSMAPOSL])
def test_priors_run_on_a_kem_system_matrix(algorithm):
    """The paths that call get_weighting_subset(subset_idx): a prior's beta scale (both), BSREM's step."""
    system_matrix, kem = _system_matrices()
    truth = torch.zeros(SHAPE)
    truth[5:11, 5:11, 2:6] = 10.0
    projections = torch.poisson(system_matrix.forward(truth.to(pytomography.device)).cpu(),
                                generator=torch.Generator().manual_seed(1)).to(pytomography.device)
    reconstruction = algorithm(PoissonLogLikelihood(kem, projections), prior=RelativeDifferencePrior(beta=0.1, gamma=2))
    image = reconstruction(n_iters=2, n_subsets=4)
    assert image.shape == SHAPE and torch.isfinite(image).all() and image.sum() > 0
