"""The Poisson log-likelihood of emission data (SPECT, PET)."""
from __future__ import annotations
from typing import Callable
import pytomography
import torch
from .likelihood import Likelihood, _rows_per_block

class PoissonLogLikelihood(Likelihood):
    r"""The Poisson log-likelihood :math:`L(g|f) = \sum_i g_i \ln(Hf+s)_i - (Hf+s)_i` (up to terms without :math:`f`).

    :math:`g` is the measured data, :math:`H` the system matrix, :math:`s` the additive term (scatter, randoms) and
    :math:`f` the object. The likelihood of OSEM, OSMAPOSL, BSREM and the other emission algorithms.

    Args:
        system_matrix (SystemMatrix): The system matrix :math:`H`.
        projections (torch.Tensor | None, optional): The measured data :math:`g`, with Poisson statistics (left out for
            list mode). A :class:`~pytomography.io.PET.LazySinogram` is accepted too. Defaults to None.
        additive_term (torch.Tensor, optional): The additive term :math:`s`, added after forward projection. Defaults
            to None.
        additive_term_variance_estimate (Callable, optional): A function that applies the variance of the additive
            term, for uncertainty estimates. Defaults to None.

    Example:
        .. code-block:: python

            likelihood = PoissonLogLikelihood(system_matrix, photopeak, additive_term=scatter)
            recon = OSEM(likelihood)(n_iters=4, n_subsets=8)
    """
                
    def compute_gradient(
        self,
        object: torch.Tensor,
        subset_idx: int | None = None,
        norm_BP_subset_method: str = 'subset_specific'
        ) -> torch.Tensor:
        r"""The gradient :math:`\nabla_f L(g|f) = H_m^T \left(g_m / (H_m f + s_m)\right) - H_m^T 1` over subset :math:`m`.

        A bin in which no counts are expected, :math:`(H_m f + s_m)_i = 0`, is left out (its ratio is set to 1, which
        cancels against :math:`H_m^T 1`): the model says nothing can be counted there, so counts measured there (stray
        background, or the noise of a Monte Carlo forward projection that happened to predict none) cannot be explained
        by changing :math:`f`, and their ratio would be infinite. With an exact projector such a bin back projects to
        nothing either way. A system matrix with a ``ratio_limit`` (the Monte Carlo ones, whose forward projection is
        noisy) also has the ratio capped at that value.

        Args:
            object (torch.Tensor): The object :math:`f`, [Lx, Ly, Lz].
            subset_idx (int | None, optional): Subset index :math:`m`. Defaults to None: all the projections.
            norm_BP_subset_method (str, optional): Not used: :math:`H_m^T 1` is always the subset's own. Accepted for
                the interface of the likelihoods. Defaults to ``'subset_specific'``.

        Returns:
            torch.Tensor: The gradient, [Lx, Ly, Lz].
        """
        proj_subset = self._get_projection_subset(self.projections, subset_idx)
        FP = self._forward_with_additive_term(object, subset_idx)
        norm_BP = self._get_normBP(subset_idx)
        if self._is_own_copy(proj_subset) and proj_subset.shape == FP.shape and proj_subset.dtype == FP.dtype and proj_subset.device == FP.device:
            # g / (Hf + s + delta) in the memory of this subset's copy of the data, a block of rows at a time, so that a
            # subset holds two arrays of its size (the data and the expected projections) rather than three
            rows = _rows_per_block(FP)
            for start in range(0, FP.shape[0], rows):
                block, expected = proj_subset[start:start + rows], FP[start:start + rows]
                block.div_(expected + pytomography.delta)
                block[expected < pytomography.delta] = 1      # no counts expected: the bin is left out (see above)
            ratio = proj_subset
        else:
            # computed in the memory of the denominator (a new tensor) when the shapes allow
            ratio = FP + pytomography.delta
            if ratio.shape == proj_subset.shape and ratio.dtype == proj_subset.dtype and ratio.device == proj_subset.device:
                ratio = torch.div(proj_subset, ratio, out=ratio)
            else:
                ratio = proj_subset / ratio
            if ratio.shape == FP.shape:
                rows = _rows_per_block(FP)
                for start in range(0, FP.shape[0], rows):
                    ratio[start:start + rows][FP[start:start + rows] < pytomography.delta] = 1
            else:
                ratio = torch.where(FP < pytomography.delta, torch.ones_like(ratio), ratio)
        del proj_subset
        limit = getattr(self.system_matrix, 'ratio_limit', None)
        if limit is not None:    # a system matrix whose forward projection is noisy (Monte Carlo) bounds the ratio
            ratio.clamp_(max=float(limit))
        return self.system_matrix.backward(ratio, subset_idx) - norm_BP
    
    def _expected_projections(
        self,
        object: torch.Tensor,
        precomputed_forward_projection: torch.Tensor | None,
        subset_idx: int | None,
    ) -> torch.Tensor:
        """Expected projections ``Hf + s`` for the second-derivative operators."""
        if precomputed_forward_projection is not None:
            return precomputed_forward_projection
        FP = self.system_matrix.forward(object, subset_idx)
        if self.additive_term is not None:
            FP = FP + self._get_projection_subset(self.additive_term, subset_idx).to(FP.device, FP.dtype)
        return FP

    def compute_gradient_ff(
        self,
        object: torch.Tensor,
        precomputed_forward_projection: torch.Tensor | None = None,
        subset_idx: int = None,
        ) -> Callable:
        r"""The second derivative :math:`\nabla_{ff} L(g|f) = -H^T \left(g/(Hf+s)^2\right) H`, as an operator.

        Bins with :math:`(H_m f + s_m)_i < \delta` (left out by :meth:`compute_gradient`) contribute zero.

        Args:
            object (torch.Tensor): The object :math:`f`, [Lx, Ly, Lz].
            precomputed_forward_projection (torch.Tensor | None, optional): The expected projections :math:`Hf + s`.
                Defaults to None: :math:`Hf + s` is computed.
            subset_idx (int, optional): Subset index :math:`m`. Defaults to None: all the projections.

        Returns:
            Callable: A function that applies the operator to an object.
        """
        FP = self._expected_projections(object, precomputed_forward_projection, subset_idx)
        proj_subset = self._get_projection_subset(self.projections, subset_idx)
        valid = FP >= pytomography.delta
        denom = (FP + pytomography.delta) ** 2
        def operator(input):
            input = self.system_matrix.forward(input, subset_idx)
            input = torch.where(valid, input * proj_subset / denom, torch.zeros_like(input))
            return -self.system_matrix.backward(input, subset_idx)
        return operator
    
    def compute_gradient_gf(
        self,
        object,
        precomputed_forward_projection = None,
        subset_idx=None,
        ):
        r"""The second derivative :math:`\nabla_{gf} L(g|f) = H / (Hf+s)`, as an operator.

        Bins with :math:`(H_m f + s_m)_i < \delta` (left out by :meth:`compute_gradient`) contribute zero.

        Args:
            object (torch.Tensor): The object :math:`f`, [Lx, Ly, Lz].
            precomputed_forward_projection (torch.Tensor | None, optional): The expected projections :math:`Hf + s`.
                Defaults to None: :math:`Hf + s` is computed.
            subset_idx (int, optional): Subset index :math:`m`. Defaults to None: all the projections.

        Returns:
            Callable: A function that applies the operator to an object (giving projections).
        """
        FP = self._expected_projections(object, precomputed_forward_projection, subset_idx)
        valid = FP >= pytomography.delta
        denom = FP + pytomography.delta
        def operator(input):
            input = self.system_matrix.forward(input, subset_idx)
            return torch.where(valid, input / denom, torch.zeros_like(input))
        return operator
    
    def compute_gradient_sf(
        self,
        object,
        precomputed_forward_projection = None,
        subset_idx=None,
        ):
        r"""The second derivative :math:`\nabla_{sf} L(g|f,s) = -g H / (Hf+s)^2`, as an operator (:math:`s` the scatter).

        Bins with :math:`(H_m f + s_m)_i < \delta` (left out by :meth:`compute_gradient`) contribute zero.

        Args:
            object (torch.Tensor): The object :math:`f`, [Lx, Ly, Lz].
            precomputed_forward_projection (torch.Tensor | None, optional): The expected projections :math:`Hf + s`.
                Defaults to None: :math:`Hf + s` is computed.
            subset_idx (int, optional): Subset index :math:`m`. Defaults to None: all the projections.

        Returns:
            Callable: A function that applies the operator to an object (giving projections).
        """
        proj_subset = self._get_projection_subset(self.projections, subset_idx)
        FP = self._expected_projections(object, precomputed_forward_projection, subset_idx)
        valid = FP >= pytomography.delta
        denom = (FP + pytomography.delta) ** 2
        def operator(input):
            input = self.system_matrix.forward(input, subset_idx)
            return torch.where(valid, -input * proj_subset / denom, torch.zeros_like(input))
        return operator
