"""Conjugate gradients for least-squares reconstruction, weighted or not, with or without a quadratic penalty."""
from __future__ import annotations

from itertools import product

import torch

import pytomography
from pytomography.likelihoods import NegativeMSELikelihood
from pytomography.priors import QuadraticPrior


def _check_symmetric(prior: QuadraticPrior) -> None:
    """Raises ValueError unless the prior's gradient is a symmetric, positive semidefinite linear operator."""
    if prior.beta < 0 or prior.delta <= 0:
        raise ValueError("CGLS requires a prior with non-negative beta and positive delta")
    if prior.obj2obj_transforms:
        raise ValueError("CGLS takes no prior with obj2obj_transforms: its gradient is not symmetric")
    if torch.any(prior.FOV_scale != prior.FOV_scale.flatten()[0]):
        raise ValueError("CGLS takes no prior whose scale varies over the field of view: its gradient is not symmetric")
    shape = prior.object_meta.shape
    for shift in product((-1, 0, 1), repeat=3):
        if shift <= (0, 0, 0):
            continue
        # voxels r with a neighbour s = r + shift inside the image, and those neighbours
        r = tuple(slice(max(0, -d), n - max(0, d)) for d, n in zip(shift, shape))
        s = tuple(slice(max(0, d), n - max(0, -d)) for d, n in zip(shift, shape))
        there, back = (torch.as_tensor(prior.weight(d), dtype=pytomography.dtype).expand(shape) for d in (shift, tuple(-d for d in shift)))
        if torch.any(there < 0) or torch.any(back < 0) or not torch.allclose(there[r], back[s], atol=0):
            raise ValueError("CGLS requires neighbour weights that are non-negative and the same in both directions "
                             "(TopNAnatomyNeighbourWeight's are not)")


class CGLS:
    r"""Minimise :math:`\frac12\|W^{1/2}(Hf+s-g)\|_2^2` without constraining the sign of the image.

    This is conjugate gradients on the normal equations, implemented using forward and back projections without
    forming :math:`H^T H`. :math:`W` is the diagonal of the likelihood's ``weights`` (the identity without them):
    weights of one over each bin's variance give weighted least squares, closer to the Poisson likelihood for counts
    (:func:`~pytomography.likelihoods.poisson_weights` makes them from the data).
    An optional fixed positive diagonal inverse preconditioner applies preconditioned CG to
    the same equations. It changes the iterations, not the full-rank least-squares solution.

    ``system_matrix.backward`` must be the adjoint of ``forward`` (PyTomography's SPECT projectors are, to float
    rounding). An approximate back projector does not provide the CGLS convergence guarantee. Check the adjoint
    relation before using a new projector. There are no ordered subsets or positivity
    clipping. Least squares, even weighted, is not a Poisson likelihood; early stopping can regularise an
    ill-conditioned problem.

    A quadratic prior :math:`V` regularises it instead, so that the image depends on :math:`\beta` and not on when the
    iterations stop: penalised (weighted) least squares, the :math:`f` where
    :math:`\alpha H^TW(g-s-Hf) = \nabla V(f)`, with the likelihood's ``scaling_constant`` :math:`\alpha` and the
    gradient :class:`~pytomography.priors.QuadraticPrior` gives.

    With the default zero initial image and no preconditioner, a rank-deficient problem approaches the minimum-norm
    least-squares solution. A nonzero initial image retains its null-space component; a preconditioner can change
    which solution is selected when the solution is not unique.

    Args:
        likelihood (NegativeMSELikelihood): Least-squares data, system matrix, additive background and weights.
            Its positive ``scaling_constant`` changes the minimiser only with a prior, whose weight is relative to it.
            Projections must be a dense tensor.
        object_initial (torch.Tensor | None, optional): Initial image, [Lx, Ly, Lz], in the reconstructed image's
            units. Copied to ``pytomography.device`` and ``pytomography.dtype``. Defaults to a zero image.
        preconditioner (torch.Tensor | None, optional): Fixed positive diagonal inverse preconditioner, with the
            image's shape, on any device. For Jacobi preconditioning use the reciprocal diagonal of :math:`H^T H`.
            Defaults to the identity. With weights, for Jacobi preconditioning use the reciprocal diagonal of
            :math:`H^T W H`, e.g. ``1 / H.backward(weights * H.forward(ones))`` for a non-negative :math:`H`.
        prior (QuadraticPrior | None, optional): Quadratic penalty. Its neighbour weights must be the same in both
            directions, and it can have no ``obj2obj_transforms``. Defaults to None: no penalty.
    """

    def __init__(
        self,
        likelihood: NegativeMSELikelihood,
        object_initial: torch.Tensor | None = None,
        preconditioner: torch.Tensor | None = None,
        prior: QuadraticPrior | None = None,
    ) -> None:
        self.likelihood = likelihood
        self.system_matrix = likelihood.system_matrix
        if likelihood.scaling_constant <= 0:
            raise ValueError("CGLS requires a positive least-squares scaling constant")
        if object_initial is None:
            self.object_prediction = torch.zeros(self.system_matrix.object_meta.shape,
                                                 device=pytomography.device, dtype=pytomography.dtype)
        else:
            self.object_prediction = object_initial.to(device=pytomography.device, dtype=pytomography.dtype).clone()
        self.preconditioner = None
        if preconditioner is not None:
            self.preconditioner = preconditioner.to(self.object_prediction).clone()
            if self.preconditioner.shape != self.object_prediction.shape or not torch.all(
                torch.isfinite(self.preconditioner) & (self.preconditioner > 0)
            ):
                raise ValueError("preconditioner must be finite, positive and have the image's shape")
        self.prior = prior
        if prior is not None:
            if not isinstance(prior, QuadraticPrior):
                raise ValueError("CGLS requires a QuadraticPrior: the gradient of other priors is not linear")
            self._set_up_prior()
            _check_symmetric(prior)
        self.normal_residual_norms: list[float] = []
        self.converged = False
        self.iterations = 0

    def _precondition(self, residual: torch.Tensor) -> torch.Tensor:
        return residual if self.preconditioner is None else self.preconditioner * residual

    def _set_up_prior(self) -> None:
        self.prior.set_object_meta(self.system_matrix.object_meta)
        self.prior.set_FOV_scale(self.system_matrix._get_prior_FOV_scale())
        self.prior.set_beta_scale(1.0)

    def _penalty_gradient(self, object: torch.Tensor) -> torch.Tensor | float:
        if self.prior is None:
            return 0.0
        self.prior.set_object(object)
        return self.prior(derivative_order=1) / self.likelihood.scaling_constant

    @torch.no_grad()
    def __call__(self, n_iters: int, rtol: float = 1e-6, atol: float = 0.0) -> torch.Tensor:
        r"""Reconstruct, restarting conjugate directions from the current image on each call.

        Stops when :math:`\|H^TW(g-s-Hf)\|_2 \leq \max(\mathrm{rtol}\|H^TW(g-s)\|_2,\mathrm{atol})` or after
        ``n_iters`` updates; with a prior, :math:`\nabla V(f)/\alpha` is subtracted from the normal residual on the
        left. ``normal_residual_norms`` contains the initial norm and the norms after each update. ``iterations`` and
        ``converged`` describe this call. The final residual is recomputed from the image before declaring
        convergence, since recursively updated residuals can drift in finite precision.

        Args:
            n_iters (int): Maximum number of updates, non-negative.
            rtol (float, optional): Relative normal-residual tolerance. Defaults to 1e-6.
            atol (float, optional): Absolute normal-residual tolerance, in backprojected-data units. Defaults to 0.

        Returns:
            torch.Tensor: Image [Lx, Ly, Lz], on ``pytomography.device``. Negative estimates are retained.
        """
        if n_iters < 0 or rtol < 0 or atol < 0:
            raise ValueError("iteration count and tolerances must be non-negative")
        forward, backward = self.system_matrix.forward, self.system_matrix.backward
        predicted = forward(self.object_prediction)
        data = self.likelihood.projections.to(predicted)
        if self.likelihood.additive_term is not None:
            data = data - self.likelihood.additive_term.to(predicted)
        weights = self.likelihood.weights
        weigh = (lambda y: y) if weights is None else (lambda y, w=weights.to(predicted): w * y)
        residual = data - predicted
        if self.prior is not None:
            self._set_up_prior()  # another algorithm may have used the prior since
        penalty = self._penalty_gradient(self.object_prediction)
        gradient = backward(weigh(residual)) - penalty
        tolerance = max(atol, rtol * float(torch.linalg.vector_norm(backward(weigh(data)))))
        norm = float(torch.linalg.vector_norm(gradient))
        self.normal_residual_norms = [norm]
        self.iterations = 0
        self.converged = norm <= tolerance
        z = self._precondition(gradient)
        direction = z.clone()
        gamma = torch.sum(gradient * z)

        for _ in range(n_iters):
            if self.converged:
                break
            projected = forward(direction)
            denominator = torch.sum(weigh(projected) * projected)
            if self.prior is not None:
                penalty_direction = self._penalty_gradient(direction)
                denominator = denominator + torch.sum(direction * penalty_direction).to(denominator.device)
            if not torch.isfinite(denominator) or denominator <= 0:
                raise RuntimeError("CGLS direction has no finite positive projection norm; check the adjoint pair")
            alpha = gamma / denominator.to(gamma.device)
            self.object_prediction.add_(direction * alpha)
            residual.sub_(projected * alpha.to(projected.device))
            if self.prior is not None:
                penalty = penalty + alpha * penalty_direction
            gradient = backward(weigh(residual)) - penalty
            norm = float(torch.linalg.vector_norm(gradient))
            self.iterations += 1
            if norm <= tolerance:
                residual = data - forward(self.object_prediction)
                penalty = self._penalty_gradient(self.object_prediction)
                gradient = backward(weigh(residual)) - penalty
                norm = float(torch.linalg.vector_norm(gradient))
                self.converged = norm <= tolerance
                # A residual replacement requires a restart to retain conjugacy assumptions.
                z = self._precondition(gradient)
                direction = z.clone()
                gamma = torch.sum(gradient * z)
            else:
                z = self._precondition(gradient)
                gamma_next = torch.sum(gradient * z)
                direction = z + (gamma_next / gamma) * direction
                gamma = gamma_next
            self.normal_residual_norms.append(norm)
        return self.object_prediction
