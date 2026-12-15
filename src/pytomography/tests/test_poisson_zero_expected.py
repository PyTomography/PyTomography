"""PoissonLogLikelihood leaves out bins in which no counts are expected."""
import torch

import pytomography
from pytomography.likelihoods import PoissonLogLikelihood
from pytomography.projectors import SystemMatrix


class _Diagonal(SystemMatrix):
    """A system matrix that multiplies each bin by a weight (some of them zero)."""

    def __init__(self, weights):
        self.weights = weights
        self.proj2proj_transforms, self.obj2obj_transforms = [], []

    def set_n_subsets(self, n_subsets):
        self.subset_indices_array = [torch.arange(self.weights.shape[0])]

    def get_projection_subset(self, projections, subset_idx):
        return projections

    def get_weighting_subset(self, subset_idx):
        return 1.0

    def forward(self, object, subset_idx=None):
        return object * self.weights

    def backward(self, proj, subset_idx=None):
        return proj * self.weights

    def compute_normalization_factor(self, subset_idx=None):
        return self.weights.clone()


def test_bins_with_no_expected_counts_are_left_out():
    """Counts measured where the model predicts none (stray background, Monte Carlo noise) do not make the gradient
    infinite: the bin is left out, and the other bins' gradient is unchanged."""
    device = pytomography.device
    weights = torch.tensor([[1.0, 2.0, 0.0, 0.5]], device=device)
    measured = torch.tensor([[3.0, 2.0, 5.0, 0.0]], device=device)          # 5 counts where nothing can be expected
    f = torch.tensor([[2.0, 1.0, 4.0, 2.0]], device=device)
    likelihood = PoissonLogLikelihood(_Diagonal(weights), measured)
    likelihood._set_n_subsets(1)
    gradient = likelihood.compute_gradient(f)
    expected = weights * (measured / (f * weights).clamp_min(1e-30)) * (weights > 0) - weights
    assert torch.isfinite(gradient).all()
    assert torch.allclose(gradient, expected, rtol=1e-5, atol=1e-6)
    assert float(gradient[0, 2]) == 0.0
