"""Tests for OSSPS (ordered-subsets separable paraboloidal surrogates) reconstruction."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch
from scipy.optimize import minimize
from test_contracts_spect import tiny_spect_system

import pytomography
from pytomography.algorithms import BSREM, OSSPS
from pytomography.algorithms.ossps import _poisson_optimal_curvature
from pytomography.callbacks import DataStorageCallback
from pytomography.likelihoods import (
    NegativeMSELikelihood,
    PoissonLogLikelihood,
    SARTWeightedNegativeMSELikelihood,
)
from pytomography.metadata import ObjectMeta, ProjMeta
from pytomography.priors import (
    EuclideanNeighbourWeight,
    LogCoshPrior,
    NearestNeighbourPrior,
    Prior,
    QuadraticPrior,
    RelativeDifferencePrior,
)
from pytomography.projectors import SystemMatrix


class SubsetMatrixSystem(SystemMatrix):
    """Explicit non-negative matrix system supporting ordered subsets and memory estimates."""

    def __init__(self, matrix: np.ndarray, shape: tuple[int, int, int] | None = None):
        self.matrix = torch.as_tensor(matrix, dtype=pytomography.dtype, device=pytomography.device)
        n_rows, n_cols = self.matrix.shape
        if shape is None:
            shape = (n_cols, 1, 1)
        assert math.prod(shape) == n_cols
        super().__init__(ObjectMeta((1.0, 1.0, 1.0), shape), ProjMeta(torch.zeros(n_rows)))
        self.subset_indices_array: list[torch.Tensor] = []

    def set_n_subsets(self, n_subsets: int) -> None:
        self._check_n_subsets(n_subsets, self.matrix.shape[0], views="rows")
        indices = torch.arange(self.matrix.shape[0], device=self.matrix.device)
        self.subset_indices_array = [indices[k::n_subsets] for k in range(n_subsets)]

    def get_projection_subset(self, projections: torch.Tensor, subset_idx: int | None) -> torch.Tensor:
        if subset_idx is None or projections.numel() == 1:
            return projections
        return projections[self.subset_indices_array[subset_idx].to(projections.device)]

    def forward(self, object: torch.Tensor, subset_idx: int | None = None) -> torch.Tensor:
        rows = self.matrix if subset_idx is None else self.matrix[self.subset_indices_array[subset_idx]]
        return rows @ object.to(rows).reshape(-1)

    def backward(self, projections: torch.Tensor, subset_idx: int | None = None) -> torch.Tensor:
        rows = self.matrix if subset_idx is None else self.matrix[self.subset_indices_array[subset_idx]]
        return (rows.T @ projections.to(rows)).reshape(self.object_meta.shape)

    def compute_normalization_factor(self, subset_idx: int | None = None) -> torch.Tensor:
        n_rows = self.matrix.shape[0] if subset_idx is None else len(self.subset_indices_array[subset_idx])
        return self.backward(torch.ones(n_rows, dtype=self.matrix.dtype, device=self.matrix.device), subset_idx)


def _effective_prior_value(prior: Prior, x: np.ndarray, shape: tuple[int, int, int]) -> float:
    """Scalar potential V_eff(x) whose exact gradient equals prior(derivative_order=1).

    In PyTomography's nearest-neighbour priors, ``prior(0)`` sums over ordered pairs (r, s) while ``phi1`` is scaled
    differently per prior:
      - QuadraticPrior: grad(prior(0)) == (1 / delta) * prior(1) -> V_eff = delta * prior(0)
      - LogCoshPrior:   grad(prior(0)) == (2 / delta) * prior(1) -> V_eff = (delta / 2) * prior(0)
      - RelativeDifferencePrior: grad(prior(0)) == 2 * prior(1)  -> V_eff = 0.5 * prior(0)
    """
    t = torch.as_tensor(x.reshape(shape), dtype=pytomography.dtype, device=pytomography.device)
    prior.set_object(t)
    raw = float(prior(derivative_order=0))
    if isinstance(prior, QuadraticPrior):
        return float(prior.delta) * raw
    if isinstance(prior, LogCoshPrior):
        return 0.5 * float(prior.delta) * raw
    if isinstance(prior, RelativeDifferencePrior):
        return 0.5 * raw
    return raw


def _poisson_objective(
    matrix: np.ndarray,
    data: np.ndarray,
    background: np.ndarray,
    x: np.ndarray,
    prior: Prior | None = None,
    shape: tuple[int, int, int] | None = None,
) -> float:
    l = matrix @ x + background
    val = float(np.sum(np.where(data > 0, data * np.log(np.maximum(l, 1e-30)), 0.0) - l))
    if prior is not None:
        val -= _effective_prior_value(prior, x, shape)
    return val


def _mse_objective(
    matrix: np.ndarray,
    data: np.ndarray,
    background: np.ndarray,
    x: np.ndarray,
    weights: np.ndarray | None = None,
    scaling_constant: float = 1.0,
    prior: Prior | None = None,
    shape: tuple[int, int, int] | None = None,
) -> float:
    r = data - (matrix @ x + background)
    w = np.ones_like(r) if weights is None else weights
    val = -0.5 * scaling_constant * float(np.sum(w * r * r))
    if prior is not None:
        val -= _effective_prior_value(prior, x, shape)
    return val


def _solve_poisson_map_scipy(
    matrix: np.ndarray,
    data: np.ndarray,
    background: np.ndarray,
    prior: Prior | None = None,
    shape: tuple[int, int, int] | None = None,
    x0: np.ndarray | None = None,
) -> np.ndarray:
    """Reference non-negative MAP maximiser via SciPy L-BFGS-B using the exact same prior gradient."""

    def neg_obj_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        l = matrix @ x + background
        val = -(np.sum(np.where(data > 0, data * np.log(np.maximum(l, 1e-30)), 0.0) - l))
        grad = -(matrix.T @ (data / np.maximum(l, 1e-30) - 1.0))
        if prior is not None:
            val += _effective_prior_value(prior, x, shape)
            prior.set_beta_scale(1.0)
            grad += prior(derivative_order=1).cpu().numpy().astype(np.float64).reshape(-1)
        return float(val), grad

    start = np.ones(matrix.shape[1]) if x0 is None else x0.copy()
    res = minimize(
        neg_obj_and_grad,
        start,
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, None)] * matrix.shape[1],
        options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 2000},
    )
    assert res.success, res.message
    return res.x


@pytest.fixture
def double_precision():
    old_dtype = pytomography.dtype
    old_default = torch.get_default_dtype()
    pytomography.set_dtype(torch.float64)
    torch.set_default_dtype(torch.float64)
    yield
    pytomography.set_dtype(old_dtype)
    torch.set_default_dtype(old_default)


def test_diagonal_mse_solves_in_one_step(double_precision):
    """For a diagonal system with NegativeMSELikelihood, OSSPS curvature equals the exact Hessian."""
    diag = np.array([0.5, 2.0, 5.0, 10.0])
    truth = np.array([1.5, 0.0, 4.2, 0.7])
    weights = np.array([0.4, 1.0, 3.0, 0.25])
    background = np.array([0.2, 0.5, 0.1, 0.3])
    data = diag * truth + background

    system = SubsetMatrixSystem(np.diag(diag))
    likelihood = NegativeMSELikelihood(
        system,
        torch.tensor(data),
        additive_term=torch.tensor(background),
        scaling_constant=2.5,
        weights=torch.tensor(weights),
    )
    recon = OSSPS(likelihood, object_initial=torch.full((4, 1, 1), 3.0))(n_iters=1, n_subsets=1)
    # Exact up to pytomography.delta (1e-11) added to the diagonal denominator.
    np.testing.assert_allclose(recon.cpu().numpy().reshape(-1), truth, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("curvature", ["precomputed", "optimal"])
@pytest.mark.parametrize("unconstrained", [False, True])
def test_mse_matches_scipy_solution_with_and_without_nonnegativity(double_precision, curvature, unconstrained):
    """Weighted NegativeMSELikelihood converges to exact least-squares / NNLS solution."""
    rng = np.random.default_rng(17)
    matrix = rng.uniform(0.05, 1.0, size=(36, 10))
    truth = np.array([2.0, 0.0, 3.5, 0.0, 1.2, 4.0, 0.5, 0.0, 2.8, 1.0])
    if unconstrained:
        truth = truth - 1.5
    background = rng.uniform(0.1, 0.5, size=36)
    weights = rng.uniform(0.3, 2.0, size=36)
    data = matrix @ truth + background + rng.normal(0, 0.15, size=36)

    system = SubsetMatrixSystem(matrix)
    likelihood = NegativeMSELikelihood(
        system,
        torch.tensor(data),
        additive_term=torch.tensor(background),
        weights=torch.tensor(weights),
        scaling_constant=1.7,
    )
    floor = -math.inf if unconstrained else 0.0
    recon = OSSPS(
        likelihood,
        object_initial=torch.zeros(10, 1, 1),
        curvature=curvature,
        addition_after_iteration=floor,
    )(n_iters=2500, n_subsets=1)
    actual = recon.cpu().numpy().reshape(-1)

    root_w = np.sqrt(weights)
    if unconstrained:
        expected = np.linalg.lstsq(root_w[:, None] * matrix, root_w * (data - background), rcond=None)[0]
        assert actual.min() < 0
    else:
        res = minimize(
            lambda x: (
                0.5 * float(np.sum(weights * (matrix @ x + background - data) ** 2)),
                matrix.T @ (weights * (matrix @ x + background - data)),
            ),
            np.ones(10),
            jac=True,
            method="L-BFGS-B",
            bounds=[(0.0, None)] * 10,
            options={"ftol": 1e-15, "gtol": 1e-12},
        )
        expected = res.x
        assert actual.min() >= 0.0

    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("prior_kind", ["none", "quadratic", "logcosh", "rdp"])
@pytest.mark.parametrize("curvature", ["precomputed", "optimal"])
def test_poisson_map_matches_scipy_reference(double_precision, prior_kind, curvature):
    """1-subset OSSPS matches the SciPy L-BFGS-B MAP maximiser across all built-in priors."""
    rng = np.random.default_rng(23)
    shape = (2, 2, 2)
    n_vox = math.prod(shape)
    matrix = rng.uniform(0.05, 1.0, size=(32, n_vox))
    matrix[:n_vox] += 1.5 * np.eye(n_vox)
    truth = rng.uniform(0.5, 6.0, size=n_vox)
    truth[0] = 0.0
    truth[-1] = 0.0
    background = np.full(32, 1.5)
    data = rng.poisson(matrix @ truth + background).astype(np.float64)

    system = SubsetMatrixSystem(matrix, shape=shape)
    likelihood = PoissonLogLikelihood(system, torch.tensor(data), additive_term=torch.tensor(background))

    def make_prior():
        if prior_kind == "none":
            return None
        if prior_kind == "quadratic":
            return QuadraticPrior(beta=0.15, delta=1.5)
        if prior_kind == "logcosh":
            return LogCoshPrior(beta=0.2, delta=1.5)
        return RelativeDifferencePrior(beta=0.3, gamma=2.0, delta=1e-3)

    prior_ref = make_prior()
    if prior_ref is not None:
        prior_ref.set_object_meta(system.object_meta)
        prior_ref.set_FOV_scale(system._get_prior_FOV_scale())
    expected = _solve_poisson_map_scipy(matrix, data, background, prior=prior_ref, shape=shape)

    # Start from zeros: unlike multiplicative OSEM/BSREM, additive OSSPS moves off 0 cleanly.
    algo = OSSPS(
        likelihood,
        object_initial=torch.zeros(shape),
        prior=make_prior(),
        curvature=curvature,
    )
    actual = algo(n_iters=1200, n_subsets=1).cpu().numpy().reshape(-1)
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("prior_kind", ["none", "quadratic", "logcosh"])
@pytest.mark.parametrize("init_scale", [0.05, 10.0])
def test_optimal_poisson_sps_is_strictly_monotonic(double_precision, prior_kind, init_scale):
    """1-subset Poisson SPS with optimal Erdogan-Fessler curvature monotonically increases the objective."""
    rng = np.random.default_rng(7)
    shape = (3, 2, 2)
    n_vox = math.prod(shape)
    matrix = rng.uniform(0.1, 1.0, size=(32, n_vox))
    truth = rng.uniform(1.0, 5.0, size=n_vox)
    background = np.full(32, 1.0)
    data = rng.poisson(matrix @ truth + background).astype(np.float64)

    system = SubsetMatrixSystem(matrix, shape=shape)
    likelihood = PoissonLogLikelihood(system, torch.tensor(data), additive_term=torch.tensor(background))
    if prior_kind == "none":
        prior = None
    elif prior_kind == "quadratic":
        prior = QuadraticPrior(beta=0.2, delta=1.0)
    else:
        prior = LogCoshPrior(beta=0.2, delta=1.0)

    initial = torch.full(shape, init_scale * float(truth.mean()))
    algo = OSSPS(likelihood, object_initial=initial, prior=prior, curvature="optimal")

    objectives = [_poisson_objective(matrix, data, background, initial.cpu().numpy().reshape(-1), prior=algo.prior, shape=shape)]
    for _ in range(25):
        recon = algo(n_iters=1, n_subsets=1)
        objectives.append(_poisson_objective(matrix, data, background, recon.cpu().numpy().reshape(-1), prior=algo.prior, shape=shape))

    diffs = np.diff(objectives)
    assert np.all(diffs >= -1e-9), f"Objective decreased: min diff = {diffs.min()}"
    assert objectives[-1] > objectives[0]


@pytest.mark.parametrize("prior_kind", ["none", "quadratic", "logcosh"])
def test_mse_sps_is_strictly_monotonic(double_precision, prior_kind):
    """1-subset NegativeMSELikelihood SPS monotonically increases the regularised objective."""
    rng = np.random.default_rng(31)
    shape = (3, 2, 2)
    n_vox = math.prod(shape)
    matrix = rng.uniform(0.05, 1.0, size=(30, n_vox))
    truth = rng.uniform(0.5, 4.0, size=n_vox)
    background = rng.uniform(0.1, 0.5, size=30)
    weights = rng.uniform(0.5, 2.0, size=30)
    data = matrix @ truth + background + rng.normal(0, 0.2, size=30)

    system = SubsetMatrixSystem(matrix, shape=shape)
    likelihood = NegativeMSELikelihood(
        system,
        torch.tensor(data),
        additive_term=torch.tensor(background),
        weights=torch.tensor(weights),
        scaling_constant=1.5,
    )
    if prior_kind == "none":
        prior = None
    elif prior_kind == "quadratic":
        prior = QuadraticPrior(beta=0.3, delta=1.0)
    else:
        prior = LogCoshPrior(beta=0.3, delta=1.0)

    initial = torch.full(shape, 5.0)
    algo = OSSPS(likelihood, object_initial=initial, prior=prior, curvature="precomputed")

    objectives = [
        _mse_objective(
            matrix, data, background, initial.cpu().numpy().reshape(-1),
            weights=weights, scaling_constant=1.5, prior=algo.prior, shape=shape,
        )
    ]
    for _ in range(30):
        recon = algo(n_iters=1, n_subsets=1)
        objectives.append(
            _mse_objective(
                matrix, data, background, recon.cpu().numpy().reshape(-1),
                weights=weights, scaling_constant=1.5, prior=algo.prior, shape=shape,
            )
        )

    diffs = np.diff(objectives)
    assert np.all(diffs >= -1e-9), f"Objective decreased: min diff = {diffs.min()}"
    assert objectives[-1] > objectives[0]


def test_relaxed_ordered_subsets_eliminates_limit_cycle_and_converges(double_precision):
    """Diminishing relaxation converges closer to the exact MAP solution than unrelaxed ordered subsets."""
    rng = np.random.default_rng(101)
    shape = (3, 3, 1)
    n_vox = math.prod(shape)
    # Intentionally unbalanced subsets so unrelaxed OS has a clear limit cycle.
    matrix = rng.uniform(0.05, 1.0, size=(36, n_vox))
    matrix[:9] *= 2.0
    truth = rng.uniform(1.0, 6.0, size=n_vox)
    background = np.full(36, 1.0)
    data = rng.poisson(matrix @ truth + background).astype(np.float64)

    system = SubsetMatrixSystem(matrix, shape=shape)
    prior_ref = QuadraticPrior(beta=0.2, delta=1.0)
    prior_ref.set_object_meta(system.object_meta)
    prior_ref.set_FOV_scale(system._get_prior_FOV_scale())
    expected = _solve_poisson_map_scipy(matrix, data, background, prior=prior_ref, shape=shape)

    likelihood_unrelaxed = PoissonLogLikelihood(
        SubsetMatrixSystem(matrix, shape=shape),
        torch.tensor(data),
        additive_term=torch.tensor(background),
    )
    unrelaxed = OSSPS(
        likelihood_unrelaxed,
        object_initial=torch.ones(shape),
        prior=QuadraticPrior(beta=0.2, delta=1.0),
        relaxation_sequence=lambda _: 1.0,
    )(n_iters=400, n_subsets=4).cpu().numpy().reshape(-1)

    likelihood_relaxed = PoissonLogLikelihood(
        SubsetMatrixSystem(matrix, shape=shape),
        torch.tensor(data),
        additive_term=torch.tensor(background),
    )
    relaxed = OSSPS(
        likelihood_relaxed,
        object_initial=torch.ones(shape),
        prior=QuadraticPrior(beta=0.2, delta=1.0),
        relaxation_sequence=lambda n: 1.0 / (0.08 * n + 1.0),
    )(n_iters=400, n_subsets=4).cpu().numpy().reshape(-1)

    err_unrelaxed = float(np.linalg.norm(unrelaxed - expected))
    err_relaxed = float(np.linalg.norm(relaxed - expected))
    assert err_relaxed < err_unrelaxed
    assert err_relaxed < 1e-2


def test_poisson_optimal_curvature_continuous_across_taylor_threshold(double_precision):
    """Exact formula and small-x Taylor expansion agree smoothly at the crossover threshold."""
    s = torch.tensor([2.0, 2.0, 2.0, 2.0], dtype=torch.float64)
    g = torch.tensor([5.0, 5.0, 5.0, 5.0], dtype=torch.float64)
    # Test exact l=s, just below threshold, just above threshold, and large x.
    l = s * torch.tensor([1.0, 1.0 + 0.99e-4, 1.0 + 1.01e-4, 5.0], dtype=torch.float64)
    c = _poisson_optimal_curvature(g, l, s)
    assert torch.all(torch.isfinite(c))
    assert c[0].item() == pytest.approx(5.0 / 4.0, rel=1e-12)
    assert abs(c[1].item() - c[2].item()) < 1e-4
    # Curvature must be strictly decreasing with l > s and >= -h''(l) = g / l^2.
    assert c[0] > c[1] > c[2] > c[3] > 0
    assert torch.all(c >= g / (l * l) - 1e-12)


@pytest.mark.parametrize("curvature", ["precomputed", "optimal"])
@pytest.mark.parametrize("prior_cls", [None, QuadraticPrior, LogCoshPrior, RelativeDifferencePrior])
def test_spect_system_matrix_reconstruction_and_agreement_with_bsrem(curvature, prior_cls):
    """OSSPS reconstructs a 3D SPECT phantom with subsets and agrees with BSREM."""
    H, truth, _ = tiny_spect_system(attenuation=True, psf=False)
    clean_proj = H.forward(truth)
    scatter = torch.full_like(clean_proj, 0.2)
    projections = clean_proj + scatter
    likelihood = PoissonLogLikelihood(H, projections, additive_term=scatter)
    prior = None if prior_cls is None else prior_cls(beta=0.05)

    algo = OSSPS(
        likelihood,
        prior=prior,
        curvature=curvature,
        relaxation_sequence=lambda n: 1.0 / (0.1 * n + 1.0),
    )
    recon = algo(n_iters=8, n_subsets=3)
    assert recon.shape == truth.shape
    assert torch.all(torch.isfinite(recon))
    assert float(recon.min()) >= 0.0
    assert float(recon.max()) > 0.0
    # Forward projection matches measured projections closely.
    rel_err = float(torch.linalg.vector_norm(H.forward(recon) + scatter - projections) / torch.linalg.vector_norm(projections))
    assert rel_err < 0.08

    if prior_cls is RelativeDifferencePrior and curvature == "precomputed":
        H_bsrem, _, _ = tiny_spect_system(attenuation=True, psf=False)
        bsrem = BSREM(
            PoissonLogLikelihood(H_bsrem, projections, additive_term=scatter),
            prior=RelativeDifferencePrior(beta=0.05),
            relaxation_sequence=lambda n: 1.0 / (0.1 * n + 1.0),
        )(n_iters=15, n_subsets=3)
        ossps_ref = OSSPS(
            PoissonLogLikelihood(H, projections, additive_term=scatter),
            prior=RelativeDifferencePrior(beta=0.05),
            relaxation_sequence=lambda n: 1.0 / (0.1 * n + 1.0),
        )(n_iters=15, n_subsets=3)
        corr = float(np.corrcoef(bsrem.cpu().numpy().ravel(), ossps_ref.cpu().numpy().ravel())[0, 1])
        assert corr > 0.98


def test_support_mask_callback_continuation_and_input_immutability(double_precision):
    """Support mask, DataStorageCallback, continuation calls, and immutable object_initial work together."""
    rng = np.random.default_rng(13)
    shape = (2, 2, 2)
    matrix = rng.uniform(0.1, 1.0, size=(20, 8))
    support_np = np.array([1, 1, 1, 1, 0, 0, 1, 0], dtype=np.float64)
    truth = np.array([2.0, 1.5, 3.0, 0.5, 0.0, 0.0, 2.5, 0.0])
    background = np.full(20, 0.5)
    data = matrix @ truth + background

    system = SubsetMatrixSystem(matrix, shape=shape)
    likelihood = PoissonLogLikelihood(system, torch.tensor(data), additive_term=torch.tensor(background))
    initial = torch.full(shape, 1.2)
    initial_copy = initial.clone()
    support = torch.tensor(support_np.reshape(shape), dtype=torch.bool)

    callback = DataStorageCallback(likelihood, initial)
    algo = OSSPS(likelihood, object_initial=initial, support=support)
    first = algo(n_iters=3, n_subsets=2, callback=callback).clone()
    # Caller's initial tensor must not be modified.
    torch.testing.assert_close(initial, initial_copy)
    # Outside support must remain strictly zero.
    assert torch.all(first[~support] == 0)
    # Callback recorded initial + 3*2 subiterations.
    assert len(callback.objects) == 1 + 6
    # Continuing reconstruction progresses further toward the truth.
    second = algo(n_iters=30, n_subsets=2)
    assert torch.all(second[~support] == 0)
    assert float(torch.linalg.vector_norm(second.reshape(-1) - torch.tensor(truth))) < float(
        torch.linalg.vector_norm(first.reshape(-1) - torch.tensor(truth))
    )


def test_listmode_scalar_projections_and_zero_data_edge_case(double_precision):
    """Handles broadcast list-mode projections=None and all-zero projections without NaN or Inf."""
    matrix = np.array([[1.0, 0.2], [0.2, 1.0], [0.5, 0.5]])
    system = SubsetMatrixSystem(matrix)
    # List-mode style: projections=None stores tensor([1.]).
    lm_likelihood = PoissonLogLikelihood(system, projections=None, additive_term=torch.full((3,), 0.2))
    lm_recon = OSSPS(lm_likelihood, curvature="precomputed")(n_iters=5, n_subsets=1)
    assert torch.all(torch.isfinite(lm_recon)) and float(lm_recon.min()) >= 0.0
    lm_opt = OSSPS(lm_likelihood, curvature="optimal")(n_iters=5, n_subsets=1)
    assert torch.all(torch.isfinite(lm_opt)) and float(lm_opt.min()) >= 0.0

    # All-zero measured counts with no additive term should drive object cleanly to 0.
    zero_likelihood = PoissonLogLikelihood(system, projections=torch.zeros(3))
    zero_recon = OSSPS(zero_likelihood, object_initial=torch.ones(2, 1, 1))(n_iters=5, n_subsets=1)
    assert torch.all(torch.isfinite(zero_recon))
    torch.testing.assert_close(zero_recon.cpu(), torch.zeros(2, 1, 1, dtype=torch.float64))

    # Positive counts with additive_term=None under optimal curvature uses local Newton curvature cleanly.
    no_bg_data = torch.tensor([1.4, 2.2, 1.5], dtype=torch.float64)
    no_bg_likelihood = PoissonLogLikelihood(system, projections=no_bg_data, additive_term=None)
    no_bg_recon = OSSPS(no_bg_likelihood, object_initial=torch.ones(2, 1, 1), curvature="optimal")(n_iters=30, n_subsets=1)
    assert torch.all(torch.isfinite(no_bg_recon)) and float(no_bg_recon.min()) >= 0.0
    assert float(torch.linalg.vector_norm(system.forward(no_bg_recon) - no_bg_data)) < 0.5


def test_custom_nearest_neighbour_prior_with_second_derivatives(double_precision):
    """Any NearestNeighbourPrior subclass implementing phi2_1 and phi2_2 works with OSSPS."""

    class ScaledQuadraticPrior(NearestNeighbourPrior):
        def __init__(self, beta: float):
            super().__init__(beta=beta, weight=EuclideanNeighbourWeight())

        def phi0(self, fr, fs):
            return 0.5 * (fr - fs) ** 2

        def phi1(self, fr, fs):
            return 2.0 * (fr - fs)

        def phi2_1(self, fr, fs):
            return torch.full_like(fr, 2.0)

        def phi2_2(self, fr, fs):
            return torch.full_like(fr, -2.0)

    rng = np.random.default_rng(5)
    shape = (2, 2, 2)
    matrix = rng.uniform(0.1, 1.0, size=(24, 8))
    data = matrix @ rng.uniform(1.0, 3.0, size=8) + 0.5
    likelihood = NegativeMSELikelihood(SubsetMatrixSystem(matrix, shape=shape), torch.tensor(data))
    recon = OSSPS(likelihood, prior=ScaledQuadraticPrior(beta=0.1))(n_iters=40, n_subsets=2)
    assert torch.all(torch.isfinite(recon)) and float(recon.min()) >= 0.0


def test_estimate_memory_and_plan_memory():
    """OSSPS integrates with PyTomography's memory estimation and planning."""
    H, _, projections = tiny_spect_system(attenuation=False, psf=False)
    likelihood = PoissonLogLikelihood(H, projections)
    ossps_plain = OSSPS(likelihood)
    ossps_prior = OSSPS(likelihood, prior=QuadraticPrior(beta=0.1))
    ossps_opt = OSSPS(likelihood, curvature="optimal")
    ossps_mse_opt = OSSPS(NegativeMSELikelihood(H, projections), curvature="optimal")

    est_plain = ossps_plain.estimate_memory(n_subsets=3)
    est_prior = ossps_prior.estimate_memory(n_subsets=3)
    est_opt = ossps_opt.estimate_memory(n_subsets=3)
    est_mse_opt = ossps_mse_opt.estimate_memory(n_subsets=3)

    assert any("OSSPS" in p.name for p in est_plain.parts)
    assert est_prior.ram_gb > est_plain.ram_gb
    assert any("OSSPS" in p.name for p in est_opt.parts)
    assert any("3 subsets" in p.name for p in est_mse_opt.parts)
    # JSON round-trip check
    assert json.loads(json.dumps(est_plain.to_dict())) == est_plain.to_dict()

    plan = ossps_prior.plan_memory(ram_gb=100.0, gpu_gb=100.0, n_subsets=3)
    assert plan.fits and plan.settings["n_subsets"] == 3 and plan.title == "OSSPS (SPECTSystemMatrix)"


def test_validation_errors():
    """Invalid likelihoods, curvatures, relaxation values, and unsupported priors fail clearly."""
    system = SubsetMatrixSystem(np.eye(3))
    proj = torch.ones(3)
    mse = NegativeMSELikelihood(system, proj)

    with pytest.raises(TypeError, match="OSSPS supports"):
        OSSPS(SARTWeightedNegativeMSELikelihood(system, proj))

    with pytest.raises(ValueError, match="positive least-squares scaling constant"):
        OSSPS(NegativeMSELikelihood(system, proj, scaling_constant=0.0))

    with pytest.raises(ValueError, match="curvature"):
        OSSPS(mse, curvature="bogus")

    with pytest.raises(TypeError, match="relaxation_sequence"):
        OSSPS(mse, relaxation_sequence=1.0)  # type: ignore[arg-type]

    class UnsupportedPrior(Prior):
        def __init__(self):
            super().__init__(beta=1.0)

        def __call__(self, derivative_order: int = 0):
            return 0.0

    with pytest.raises(NotImplementedError, match="separable curvature"):
        OSSPS(mse, prior=UnsupportedPrior())

    class FirstOrderOnlyNNPrior(NearestNeighbourPrior):
        def phi0(self, fr, fs):
            return (fr - fs).abs()

        def phi1(self, fr, fs):
            return torch.sign(fr - fs)

    with pytest.raises(NotImplementedError, match="separable curvature"):
        OSSPS(mse, prior=FirstOrderOnlyNNPrior(beta=0.1))

    with pytest.raises(ValueError, match="relaxation_sequence"):
        OSSPS(mse, relaxation_sequence=lambda _: -0.5)(n_iters=1, n_subsets=1)

    with pytest.raises(ValueError, match="positive delta"):
        OSSPS(mse, prior=QuadraticPrior(beta=0.1, delta=0.0))

    with pytest.raises(ValueError, match="positive delta"):
        OSSPS(mse, prior=LogCoshPrior(beta=0.1, delta=-1.0))

    with pytest.raises(ValueError, match="non-negative iterates"):
        OSSPS(mse, prior=RelativeDifferencePrior(beta=0.1), addition_after_iteration=-math.inf)


def test_mse_optimal_switching_subsets(double_precision):
    """NegativeMSELikelihood with optimal curvature handles changing n_subsets cleanly."""
    rng = np.random.default_rng(77)
    matrix = rng.uniform(0.1, 1.0, size=(24, 6))
    data = matrix @ rng.uniform(0.5, 3.0, size=6)
    system = SubsetMatrixSystem(matrix)
    likelihood = NegativeMSELikelihood(system, torch.tensor(data))

    algo = OSSPS(likelihood, curvature="optimal", relaxation_sequence=lambda n: 1.0 / (0.1 * n + 1.0))
    r1 = algo(n_iters=2, n_subsets=2).clone()
    r2 = algo(n_iters=2, n_subsets=4).clone()
    r2b = algo(n_iters=2, n_subsets=4).clone()
    r3 = algo(n_iters=2, n_subsets=1).clone()
    r3b = algo(n_iters=2, n_subsets=1).clone()
    for recon in (r1, r2, r2b, r3, r3b):
        assert torch.all(torch.isfinite(recon))
