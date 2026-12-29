"""Independent arithmetic, acquisition and matrix checks for the phantom study."""
import numpy as np
import pytest
import torch

import pytomography
from pytomography.metadata import ObjectMeta, ProjMeta
from pytomography.projectors import SystemMatrix
from pytomography.utils.bias_noise import (reconstruct_checkpoints, region_values,
                                           sample_windows, summarize_ensemble)


def test_seeded_poisson_and_validation():
    expected = torch.full((3, 8, 8, 8), 50.0)
    a = sample_windows(expected, 0.1, 123)
    torch.testing.assert_close(a, sample_windows(expected, 0.1, 123))
    assert not torch.equal(a, sample_windows(expected, 0.1, 124))
    assert abs(float(a.mean()) - 5) < 0.2
    assert torch.equal(a, a.floor())
    with pytest.raises(ValueError):
        sample_windows(-expected, 1, 1)
    with pytest.raises(ValueError):
        sample_windows(expected, 0, 1)


def test_fixed_scale_and_negative_values_are_not_clipped():
    image = torch.tensor([[[-2., 2.], [4., 4.]]])
    mask = torch.ones_like(image, dtype=torch.bool)
    values = region_values(image, {"test": mask}, 0.5)["test"]
    assert values["mean"] == pytest.approx(1.0)
    assert values["voxel_std"] == pytest.approx(np.std([-1, 1, 2, 2]))
    with pytest.raises(ValueError):
        region_values(image, {"empty": ~mask}, 1)


def test_ensemble_mean_noise_and_rmse():
    base = dict(case="synthetic", method="CGLS", iteration=1, fraction=0.1,
                region="sphere", truth=10.0, voxel_std=1.0)
    rows = [dict(base, seed=i, mean=m) for i, m in enumerate((8., 10., 12.))]
    summary, = summarize_ensemble(rows)
    assert summary["bias_pct"] == pytest.approx(0)
    assert summary["ensemble_noise_pct"] == pytest.approx(20)
    assert summary["voxel_noise_pct"] == pytest.approx(10)
    assert summary["rmse_pct"] == pytest.approx(np.sqrt(800/3))
    assert summarize_ensemble(rows[:1])[0]["ensemble_noise_pct"] is None
    with pytest.raises(ValueError):
        summarize_ensemble(rows + rows[:1])


class PositiveMatrix(SystemMatrix):
    """Positive diagonal system with known independent voxel solution."""
    def __init__(self):
        super().__init__(ObjectMeta((1, 1, 1), (3, 1, 1)), ProjMeta(torch.zeros(3)))
        self.a = torch.tensor([1., 2., 3.], device=pytomography.device)

    def forward(self, object, subset_idx=None):
        return self.a * object.reshape(-1)

    def backward(self, projections, subset_idx=None):
        return (self.a * projections).reshape(self.object_meta.shape)

    def set_n_subsets(self, n_subsets):
        assert n_subsets == 1

    def get_projection_subset(self, projections, subset_idx):
        return projections

    def get_weighting_subset(self, subset_idx):
        return 1.

    def compute_normalization_factor(self, subset_idx=None):
        return self.a.reshape(self.object_meta.shape)


def test_actual_osem_and_preconditioned_cgls_diagonal_problem():
    system = PositiveMatrix()
    truth = torch.tensor([2., 8., 5.], device=pytomography.device)
    background = torch.zeros_like(truth)
    g = system.a * truth
    initial = torch.ones(system.object_meta.shape, device=pytomography.device)
    masks = {str(i): torch.arange(3, device=pytomography.device).reshape(3, 1, 1) == i for i in range(3)}
    rows = reconstruct_checkpoints(system, g, background, initial, [1], 1, masks, 1,
                                   (1 / system.a.square()).reshape(3, 1, 1))
    assert len(rows) == 9
    for row in rows:
        if row["method"] in {"OSEM", "PCGLS"}:
            assert row["mean"] == pytest.approx(float(truth[int(row["region"])]), abs=1e-5)


def test_three_sphere_quadrature_against_analytic_volume():
    from pytomography.utils.jaszczak_study import sphere_fraction
    for diameter in (20, 40, 72):
        fraction = sphere_fraction((128, 128, 128), (4.8, 4.8, 4.8), (64.2, 60.7, 63.5), diameter)
        exact = np.pi * diameter**3 / 6 / 1000
        assert 0 <= fraction.min() <= fraction.max() <= 1
        assert fraction.sum()*4.8**3/1000 == pytest.approx(exact, rel=0.02)


def test_paired_alternative_comparison():
    from pytomography.utils.bias_noise import paired_contrasts
    base = dict(case="matrix", fraction=0.1, iteration=1, region="sphere", truth=10.0,
                observed_peak_counts=100)
    paired = []
    for seed, a, b in [(1, 8., 9.), (2, 14., 12.)]:
        paired.extend([dict(base, seed=seed, mean=a, method="OSEM"),
                       dict(base, seed=seed, mean=b, method="CGLS")])
    result, = paired_contrasts(paired)
    assert result["n_pairs"] == 2
    assert result["delta_absolute_error_pct"] == pytest.approx(-15)
    assert result["delta_absolute_error_ci95_pct"] is None
    with pytest.raises(ValueError):
        paired_contrasts(paired[:-1])


def test_signed_adjoint_discrepancy_for_matrix():
    from pytomography.utils.bias_noise import adjoint_discrepancy
    system = PositiveMatrix()
    assert adjoint_discrepancy(system, (3, 1, 1), (3,), pytomography.device) < 1e-6
