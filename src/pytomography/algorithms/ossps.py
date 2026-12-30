r"""Ordered-subsets separable paraboloidal surrogates (OSSPS) reconstruction algorithm.

Reference:
    S. Ahn and J. A. Fessler, "Globally convergent image reconstruction for emission tomography using relaxed ordered
    subsets algorithms," *IEEE Transactions on Medical Imaging*, vol. 22, no. 5, pp. 613–626, May 2003.

    H. Erdogan and J. A. Fessler, "Ordered subsets algorithms for transmission tomography," *Physics in Medicine and
    Biology*, vol. 44, no. 11, pp. 2835–2851, Nov. 1999.
"""
from __future__ import annotations

import math
from collections.abc import Callable

import torch

import pytomography
from pytomography.likelihoods import (
    Likelihood,
    NegativeMSELikelihood,
    PoissonLogLikelihood,
)
from pytomography.priors import (
    LogCoshPrior,
    NearestNeighbourPrior,
    Prior,
    QuadraticPrior,
    RelativeDifferencePrior,
)
from pytomography.projectors.system_matrix import on_device
from pytomography.utils.memory import MemoryPart

from .preconditioned_gradient_ascent import PreconditionedGradientAscentAlgorithm

_TAYLOR_THRESHOLD = 1e-4


def _validate_prior(prior: Prior | None, addition_after_iteration: float) -> None:
    """Checks that ``prior`` has a supported separable quadratic surrogate curvature."""
    if prior is None:
        return
    if isinstance(prior, (QuadraticPrior, LogCoshPrior)):
        if float(prior.delta) <= 0:
            raise ValueError(f"{type(prior).__name__} requires a positive delta for OSSPS; got {prior.delta}")
        return
    if isinstance(prior, RelativeDifferencePrior) and addition_after_iteration < 0:
        raise ValueError("RelativeDifferencePrior requires non-negative iterates (addition_after_iteration >= 0)")
    if isinstance(prior, NearestNeighbourPrior):
        cls = type(prior)
        if cls.phi2_1 is not NearestNeighbourPrior.phi2_1 and cls.phi2_2 is not NearestNeighbourPrior.phi2_2:
            return
    raise NotImplementedError(
        f"OSSPS requires a prior with a known separable curvature (QuadraticPrior, LogCoshPrior, "
        f"RelativeDifferencePrior, or a NearestNeighbourPrior defining phi2_1 and phi2_2); "
        f"got {type(prior).__name__}"
    )


def _poisson_optimal_curvature(
    projections: torch.Tensor,
    predicted: torch.Tensor,
    additive_term: torch.Tensor | None,
) -> torch.Tensor:
    r"""Erdogan-Fessler optimal 1D paraboloidal surrogate curvature for the Poisson log-likelihood.

    For :math:`h_i(l) = g_i \ln l - l` on :math:`l \ge s_i > 0`, the tightest quadratic minoriser tangent at
    :math:`l_i` has curvature :math:`c_i(l_i) = \frac{2 g_i}{(l_i - s_i)^2}\left[\ln(l_i / s_i) - (l_i - s_i) / l_i\right]`
    for :math:`l_i > s_i` and :math:`g_i / s_i^2` at :math:`l_i = s_i`. For bins with :math:`s_i = 0`, where no finite
    global quadratic minoriser exists down to :math:`l = 0`, the local Newton curvature :math:`g_i / l_i^2` is used.
    """
    g = projections.to(device=predicted.device, dtype=predicted.dtype)
    l_safe = predicted.clamp(min=pytomography.delta)
    c_local = torch.where(predicted > pytomography.delta, g / (l_safe * l_safe), torch.zeros_like(predicted))
    if additive_term is None:
        return torch.where(g > 0, c_local, torch.zeros_like(predicted))
    s = additive_term.to(device=predicted.device, dtype=predicted.dtype)
    has_bg = s > pytomography.delta
    s_safe = torch.where(has_bg, s, torch.ones_like(s))
    x = ((predicted - s) / s_safe).clamp(min=0)
    large_x = x > _TAYLOR_THRESHOLD
    x_safe = torch.where(large_x, x, torch.ones_like(x))
    factor_large = 2.0 * (torch.log1p(x_safe) - x_safe / (1.0 + x_safe)) / (x_safe * x_safe)
    # 2 * (log1p(x) - x / (1 + x)) / x^2 = 1 - (4/3) x + (3/2) x^2 - (8/5) x^3 + ...
    factor_small = 1.0 - (4.0 / 3.0) * x + 1.5 * x * x
    factor = torch.where(large_x, factor_large, factor_small)
    c_opt = g * factor / (s_safe * s_safe)
    return torch.where(g > 0, torch.where(has_bg, c_opt, c_local), torch.zeros_like(predicted))


class OSSPS(PreconditionedGradientAscentAlgorithm):
    r"""Ordered-subsets separable paraboloidal surrogates (OSSPS) for penalised-likelihood reconstruction.

    Each subiteration updates the object additively using the separable paraboloidal surrogate diagonal curvature
    (Ahn and Fessler, *IEEE Trans. Med. Imaging*, 2003):

    .. math::

        f^{n+1} = \left[ f^{n} + \frac{\alpha(n)}{\omega_m \left(d^{\text{data}} + p(f^n)\right)}
        \left(\nabla_f L(g_m | f^n) - \omega_m \nabla_f V(f^n)\right) \right]_+,

    where :math:`\omega_m` is subset :math:`m`'s share of the projections, :math:`\alpha(n)` is a positive relaxation
    sequence, :math:`d^{\text{data}}_j = \sum_i h_{ij} c_i (H \mathbf{1})_i` is the separable data-fidelity curvature,
    and :math:`p_j` is the separable prior curvature. Because the update is additive rather than multiplicative, voxels
    at zero are not locked at zero, and with a diminishing relaxation sequence such as
    :math:`\alpha(n) = \alpha_0 / (\gamma n + 1)` ordered-subset iterates converge globally without limit cycles.

    With ``curvature='precomputed'`` (the default), :math:`d^{\text{data}}` is computed once from the data before the
    iterations start (equation 20 of Ahn and Fessler 2003 for :class:`~pytomography.likelihoods.PoissonLogLikelihood`,
    and the exact global curvature :math:`\alpha H^T (w \odot H\mathbf{1})` for
    :class:`~pytomography.likelihoods.NegativeMSELikelihood`), requiring no extra projections during iteration. With
    ``curvature='optimal'``, :class:`~pytomography.likelihoods.PoissonLogLikelihood` uses the Erdogan-Fessler optimal
    per-subiteration paraboloidal curvature (provably monotonic for one subset with :math:`\alpha(n) = 1` whenever the
    additive term is strictly positive), and :class:`~pytomography.priors.LogCoshPrior` uses its exact Huber curvature.

    Args:
        likelihood (Likelihood): The likelihood :math:`L`
            (:class:`~pytomography.likelihoods.PoissonLogLikelihood` or
            :class:`~pytomography.likelihoods.NegativeMSELikelihood`).
        object_initial (torch.Tensor | None, optional): The initial object, [Lx, Ly, Lz], in the reconstructed image's
            units. Copied to ``pytomography.device`` and ``pytomography.dtype``. Defaults to None: the system matrix's
            initial object.
        prior (Prior | None, optional): The prior :math:`V` (with its weight :math:`\beta`):
            :class:`~pytomography.priors.QuadraticPrior`, :class:`~pytomography.priors.LogCoshPrior`,
            :class:`~pytomography.priors.RelativeDifferencePrior`, or any
            :class:`~pytomography.priors.NearestNeighbourPrior` implementing ``phi2_1`` and ``phi2_2``. Defaults to
            None (unregularised).
        relaxation_sequence (Callable[[int], float], optional): The dimensionless relaxation :math:`\alpha(n) \ge 0`, a
            function of the iteration number (counted from 0; every subiteration of an iteration uses the same value).
            Defaults to 1 for every iteration.
        curvature (str, optional): Curvature mode, ``'precomputed'`` (default, fast Ahn-Fessler precomputed curvature)
            or ``'optimal'`` (per-subiteration Erdogan-Fessler optimal curvature). Defaults to ``'precomputed'``.
        addition_after_iteration (float, optional): Lower bound enforced on the object after every update, in the
            reconstructed image's units (set to ``-math.inf`` for unconstrained least squares). Defaults to 0.
        support (torch.Tensor | None, optional): Where the object can be non-zero, [Lx, Ly, Lz] (True or 1 inside):
            voxels outside it are set to 0 at the start and after every update, and excluded from :math:`H\mathbf{1}`.
            Defaults to None: everywhere.

    Example:
        .. code-block:: python

            likelihood = PoissonLogLikelihood(system_matrix, projections, additive_term=scatter)
            prior = RelativeDifferencePrior(beta=0.3, gamma=2)
            relaxation = lambda n: 1.0 / (0.1 * n + 1.0)
            recon = OSSPS(likelihood, prior=prior, relaxation_sequence=relaxation)(n_iters=10, n_subsets=8)
    """

    def __init__(
        self,
        likelihood: Likelihood,
        object_initial: torch.Tensor | None = None,
        prior: Prior | None = None,
        relaxation_sequence: Callable[[int], float] = lambda _: 1.0,
        curvature: str = "precomputed",
        addition_after_iteration: float = 0.0,
        support: torch.Tensor | None = None,
    ) -> None:
        if not isinstance(likelihood, (PoissonLogLikelihood, NegativeMSELikelihood)):
            raise TypeError(
                f"OSSPS supports PoissonLogLikelihood and NegativeMSELikelihood; got {type(likelihood).__name__}"
            )
        if isinstance(likelihood, NegativeMSELikelihood) and likelihood.scaling_constant <= 0:
            raise ValueError("OSSPS requires a positive least-squares scaling constant")
        if curvature not in ("precomputed", "optimal"):
            raise ValueError(f"curvature must be 'precomputed' or 'optimal'; got {curvature!r}")
        if not callable(relaxation_sequence):
            raise TypeError("relaxation_sequence must be callable")
        _validate_prior(prior, addition_after_iteration)

        self.relaxation_sequence = relaxation_sequence
        self.curvature = curvature
        super().__init__(
            likelihood=likelihood,
            prior=prior,
            object_initial=object_initial,
            addition_after_iteration=addition_after_iteration,
            support=support,
        )
        # Ensure float64/configured dtype and avoid mutating a caller-supplied initial tensor in place.
        self.object_prediction = self.object_prediction.to(pytomography.dtype).clone()
        self._data_curvature: torch.Tensor | None = None
        self._subset_data_curvatures: list[torch.Tensor] | None = None
        self._subset_data_curvatures_n: int = -1
        self._constant_prior_curvature: torch.Tensor | None = None

    def _memory_extra(self, n_subsets: int) -> list[MemoryPart]:
        """The algorithm's own arrays: the prior's (from the base class) plus the diagonal curvature denominator."""
        parts = super()._memory_extra(n_subsets)
        image = 4 * math.prod(self.likelihood.system_matrix.object_meta.shape)
        device = pytomography.device
        if self.curvature == "precomputed":
            n_images = 2 if isinstance(self.prior, (QuadraticPrior, LogCoshPrior)) else 1
            parts.append(MemoryPart("OSSPS: precomputed diagonal curvature", **on_device(device, n_images * image)))
        elif isinstance(self.likelihood, NegativeMSELikelihood) and n_subsets > 1:
            parts.append(
                MemoryPart(
                    f"OSSPS: subset diagonal curvatures ({n_subsets} subsets)",
                    **on_device(device, n_subsets * image),
                )
            )
        else:
            parts.append(MemoryPart("OSSPS: diagonal curvature temporary", **on_device(device, image), scope="subset"))
        return parts

    def _support_ones(self) -> torch.Tensor:
        """Indicator image on the active support (ones everywhere when no support mask is set)."""
        if self.support is not None:
            return self.support.to(device=pytomography.device, dtype=pytomography.dtype)
        return torch.ones(
            self.likelihood.system_matrix.object_meta.shape,
            device=pytomography.device,
            dtype=pytomography.dtype,
        )

    @torch.no_grad()
    def _compute_subset_mse_curvature(self, ones: torch.Tensor, subset_idx: int | None) -> torch.Tensor:
        r"""Exact separable curvature :math:`\alpha H_m^T (w_m \odot H_m \mathbf{1}_S)` for one subset."""
        gamma = self.likelihood.system_matrix.forward(ones, subset_idx)
        weighted_gamma = gamma * self.likelihood.scaling_constant
        if self.likelihood.weights is not None:
            w_subset = self.likelihood._get_projection_subset(self.likelihood.weights, subset_idx).to(gamma)
            weighted_gamma = weighted_gamma * w_subset
        curv = self.likelihood.system_matrix.backward(weighted_gamma, subset_idx)
        return curv.to(device=pytomography.device, dtype=pytomography.dtype).clamp(min=0)

    @torch.no_grad()
    def _compute_precomputed_data_curvature(self, n_subsets: int) -> torch.Tensor:
        r"""Full-data precomputed separable curvature :math:`d^{\text{data}} = \sum_m H_m^T (c_m \odot H_m \mathbf{1}_S)`."""
        ones = self._support_ones()
        subset_indices: list[int | None] = [None] if n_subsets < 2 else list(range(n_subsets))
        total = torch.zeros_like(ones)
        for subset_idx in subset_indices:
            if isinstance(self.likelihood, NegativeMSELikelihood):
                total += self._compute_subset_mse_curvature(ones, subset_idx)
                continue
            gamma = self.likelihood.system_matrix.forward(ones, subset_idx)
            proj_subset = self.likelihood._get_projection_subset(self.likelihood.projections, subset_idx).to(gamma)
            if self.likelihood.additive_term is not None:
                add_subset = self.likelihood._get_projection_subset(self.likelihood.additive_term, subset_idx).to(gamma)
                denom = torch.maximum(proj_subset, add_subset)
            else:
                denom = proj_subset
            denom_safe = denom.clamp(min=pytomography.delta)
            c_subset = torch.where(proj_subset > 0, proj_subset / (denom_safe * denom_safe), torch.zeros_like(denom_safe))
            curv = self.likelihood.system_matrix.backward(c_subset * gamma, subset_idx)
            total += curv.to(device=pytomography.device, dtype=pytomography.dtype)
        return total.clamp(min=0)

    @torch.no_grad()
    def _compute_prior_curvature(self, object: torch.Tensor) -> torch.Tensor | float:
        """Full-data separable quadratic surrogate curvature :math:`p(f)` of the prior."""
        if self.prior is None:
            return 0.0
        if isinstance(self.prior, QuadraticPrior) or (
            isinstance(self.prior, LogCoshPrior) and self.curvature == "precomputed"
        ):
            if self._constant_prior_curvature is None:
                # Constant upper-bound curvature: 2 * beta / delta * sum_s w_{r,s}
                self.prior.set_object(object)
                inv_delta = 2.0 / float(self.prior.delta)
                curv = self.prior._pair_contribution(
                    lambda fr, fs: torch.full_like(fr, inv_delta),
                    beta_scale=False,
                )
                self._constant_prior_curvature = curv.to(device=pytomography.device, dtype=pytomography.dtype).clamp(min=0)
            return self._constant_prior_curvature

        if isinstance(self.prior, LogCoshPrior):
            delta = float(self.prior.delta)

            def _log_cosh_huber_curv(fr: torch.Tensor, fs: torch.Tensor) -> torch.Tensor:
                diff = fr - fs
                scaled = diff / delta
                nonzero = scaled.abs() > 1e-7
                safe_diff = torch.where(nonzero, diff, torch.ones_like(diff))
                return torch.where(
                    nonzero,
                    2.0 * torch.tanh(scaled) / safe_diff,
                    torch.full_like(diff, 2.0 / delta),
                )

            curv = self.prior._pair_contribution(_log_cosh_huber_curv, beta_scale=False)
            return curv.to(device=pytomography.device, dtype=pytomography.dtype).clamp(min=0)

        # RelativeDifferencePrior or custom NearestNeighbourPrior defining phi2_1 and phi2_2.
        curv = self.prior._pair_contribution(
            lambda fr, fs: (self.prior.phi2_1(fr, fs) + self.prior.phi2_2(fr, fs).abs()).clamp(min=0),
            beta_scale=False,
        )
        return curv.to(device=pytomography.device, dtype=pytomography.dtype).clamp(min=0)

    def _set_n_subsets(self, n_subsets: int) -> None:
        """Sets subsets on the likelihood and prepares precomputed curvature denominators."""
        super()._set_n_subsets(n_subsets)
        if self.curvature == "precomputed":
            if self._data_curvature is None:
                self._data_curvature = self._compute_precomputed_data_curvature(n_subsets)
        elif isinstance(self.likelihood, NegativeMSELikelihood):
            if n_subsets < 2:
                if self._data_curvature is None:
                    self._data_curvature = self._compute_subset_mse_curvature(self._support_ones(), None)
            elif self._subset_data_curvatures is None or self._subset_data_curvatures_n != n_subsets:
                ones = self._support_ones()
                self._subset_data_curvatures = [
                    self._compute_subset_mse_curvature(ones, k) for k in range(n_subsets)
                ]
                self._subset_data_curvatures_n = n_subsets

    @torch.no_grad()
    def _compute_preconditioner(
        self,
        object: torch.Tensor,
        n_iter: int,
        n_subset: int | None,
    ) -> torch.Tensor:
        r"""Computes the diagonal separable paraboloidal surrogate preconditioner.

        Args:
            object (torch.Tensor): Current object estimate :math:`f^n`, [Lx, Ly, Lz].
            n_iter (int): Iteration number (counted from 0).
            n_subset (int | None): Subset index :math:`m`, or None for all projections.

        Returns:
            torch.Tensor: Diagonal preconditioner, [Lx, Ly, Lz], on ``pytomography.device``.
        """
        relaxation_factor = float(self.relaxation_sequence(n_iter))
        if not math.isfinite(relaxation_factor) or relaxation_factor < 0:
            raise ValueError(f"relaxation_sequence({n_iter}) must be finite and non-negative; got {relaxation_factor}")
        subset_weight = self.likelihood.system_matrix.get_weighting_subset(n_subset)
        prior_curvature = self._compute_prior_curvature(object)

        if self.curvature == "precomputed":
            denom = subset_weight * (self._data_curvature + prior_curvature)
        elif isinstance(self.likelihood, NegativeMSELikelihood):
            data_curv = self._data_curvature if n_subset is None else self._subset_data_curvatures[n_subset]
            denom = data_curv + subset_weight * prior_curvature
        else:
            # Optimal Erdogan-Fessler curvature reusing projections_predicted from compute_gradient().
            predicted = self.likelihood.projections_predicted
            proj_subset = self.likelihood._get_projection_subset(self.likelihood.projections, n_subset)
            add_subset = (
                None
                if self.likelihood.additive_term is None
                else self.likelihood._get_projection_subset(self.likelihood.additive_term, n_subset)
            )
            c_opt = _poisson_optimal_curvature(proj_subset, predicted, add_subset)
            gamma = self.likelihood.system_matrix.forward(self._support_ones(), n_subset)
            data_curv = (
                self.likelihood.system_matrix.backward(c_opt * gamma, n_subset)
                .to(device=pytomography.device, dtype=pytomography.dtype)
                .clamp(min=0)
            )
            denom = data_curv + subset_weight * prior_curvature

        return relaxation_factor / (denom + pytomography.delta)
