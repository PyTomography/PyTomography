"""Ensemble bias and noise for paired reconstructions of a known-truth phantom."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
import time

import numpy as np
import torch


def sample_windows(expected: torch.Tensor, fraction: float, seed: int) -> torch.Tensor:
    """Draw one independently seeded Poisson acquisition.

    Args:
        expected (torch.Tensor): Expected counts per bin for the reference acquisition,
            [W, angle, radial, axial], finite and non-negative, on any device.
        fraction (float): Acquisition exposure relative to the reference, dimensionless, positive.
        seed (int): CPU random generator seed.

    Returns:
        torch.Tensor: Poisson counts, same shape and device as expected.
    """
    if not np.isfinite(fraction) or fraction <= 0:
        raise ValueError("fraction must be finite and positive")
    if not bool(torch.all(torch.isfinite(expected) & (expected >= 0))):
        raise ValueError("expected counts must be finite and non-negative")
    rng = torch.Generator(device="cpu").manual_seed(seed)
    return torch.poisson(expected.detach().cpu() * fraction, generator=rng).to(expected.device)


def region_values(image: torch.Tensor, masks: Mapping[str, torch.Tensor],
                  concentration_scale: float) -> dict[str, dict[str, float]]:
    """Measure per-acquisition ROI means and voxel noise on a fixed concentration scale.

    Args:
        image (torch.Tensor): Reconstructed volume [Lx, Ly, Lz], on any device,
            in the system matrix's reconstructed image units.
        masks (Mapping[str, torch.Tensor]): Boolean ROI volumes of the same shape, on any device.
        concentration_scale (float): Fixed conversion factor from image units to the
            relative concentration units of phantom truth; positive and dimensionless
            for reconstructions reported as relative concentration.

    Returns:
        dict[str, dict[str, float]]: ROI mean and within-ROI population standard deviation,
        both in relative concentration units.
    """
    if not np.isfinite(concentration_scale) or concentration_scale <= 0:
        raise ValueError("concentration_scale must be finite and positive")
    if not torch.isfinite(image).all():
        raise ValueError("image has nonfinite values")
    result = {}
    for name, mask in masks.items():
        if mask.shape != image.shape or mask.dtype != torch.bool:
            raise ValueError(f"{name}: boolean mask of image shape required")
        values = image[mask.to(image.device)] * concentration_scale
        if values.numel() == 0:
            raise ValueError(f"{name}: empty region")
        result[name] = {
            "mean": float(values.mean()),
            "voxel_std": float(values.std(unbiased=False)),
        }
    return result


def summarize_ensemble(rows: Sequence[dict]) -> list[dict]:
    """Aggregate independent ROI means into bias and between-realisation noise.

    Each row identifies one isotope/case, count fraction, method, iteration,
    region and seed, with its ROI mean, voxel_std and positive truth. The
    result has the same grouping except the seed, relative bias in percent,
    sample standard deviation of ROI means (between-realisation noise) in
    percent of truth, and the mean within-ROI voxel noise (a distinct
    statistic). At least two realisations are required to report ensemble noise.

    Args:
        rows (Sequence[dict]): Per-realisation ROI results; truth, mean and
            voxel_std must use the same relative concentration units.

    Returns:
        list[dict]: One summary per group, with n, bias_pct, ensemble_noise_pct
        (None for a single realisation), voxel_noise_pct and rmse_pct.
    """
    keys = ("case", "fraction", "method", "iteration", "region")
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    summary = []
    for key, group in sorted(groups.items()):
        if len({x["seed"] for x in group}) != len(group):
            raise ValueError(f"duplicate seed in {key}")
        truth = float(group[0]["truth"])
        if truth <= 0 or not np.isfinite(truth) or any(x["truth"] != truth for x in group):
            raise ValueError(f"inconsistent or invalid truth in {key}")
        means = np.array([x["mean"] for x in group], dtype=float)
        stds = np.array([x["voxel_std"] for x in group], dtype=float)
        if not np.isfinite(means).all() or not np.isfinite(stds).all() or np.any(stds < 0):
            raise ValueError(f"invalid regional statistic in {key}")
        errors = 100 * (means / truth - 1)
        summary.append(dict(zip(keys, key), n=len(group),
                            bias_pct=float(errors.mean()),
                            ensemble_noise_pct=float(errors.std(ddof=1)) if len(group) > 1 else None,
                            voxel_noise_pct=float(100 * stds.mean() / truth),
                            rmse_pct=float(np.sqrt(np.mean(errors ** 2)))))
    return summary


@torch.no_grad()
def reconstruct_checkpoints(system_matrix, photopeak: torch.Tensor, scatter: torch.Tensor,
                            initial: torch.Tensor, iterations: Sequence[int], n_subsets: int,
                            masks: Mapping[str, torch.Tensor], concentration_scale: float,
                            preconditioner: torch.Tensor) -> list[dict]:
    """Compare OSEM, CGLS and diagonal-PCGLS on one identical acquisition.

    OSEM is evaluated along a single trajectory; CGLS prefixes are solved
    independently from the common starting image because calling CGLS again
    would restart the conjugate-direction sequence.

    Args:
        system_matrix (SystemMatrix): Matched forward and adjoint operator.
        photopeak (torch.Tensor): Measured photopeak counts [angle, radial, axial].
        scatter (torch.Tensor): Additive scatter counts with the same shape.
        initial (torch.Tensor): Common strictly nonnegative starting volume,
            in reconstruction units.
        iterations (Sequence[int]): Positive full-iteration checkpoints.
        n_subsets (int): Subsets per OSEM full iteration.
        masks (Mapping[str, torch.Tensor]): Boolean volume masks matching initial.
        concentration_scale (float): Fixed factor converting images to relative concentration.
        preconditioner (torch.Tensor): Positive diagonal inverse preconditioner
            with initial's shape on any device.

    Returns:
        list[dict]: Checkpoint and ROI statistics; elapsed_s is cumulative
        trajectory time for OSEM, prefix time for each independent CGLS run.
    """
    from pytomography.algorithms import CGLS, OSEM
    from pytomography.callbacks import Callback
    from pytomography.likelihoods import NegativeMSELikelihood, PoissonLogLikelihood

    checkpoints = sorted(set(iterations))
    if not checkpoints or any(i <= 0 for i in checkpoints) or n_subsets <= 0:
        raise ValueError("positive checkpoints and subsets required")
    result = []

    def timestamp():
        if initial.device.type == "cuda":
            torch.cuda.synchronize(initial.device)
        elif initial.device.type == "mps":
            torch.mps.synchronize()
        return time.perf_counter()

    def record(method, iteration, image, elapsed):
        for region, values in region_values(image, masks, concentration_scale).items():
            result.append(dict(method=method, iteration=iteration, region=region,
                               elapsed_s=elapsed, **values))

    class RecordOSEM(Callback):
        def __init__(self):
            self.start = timestamp()

        def run(self, object, n_iter, n_subset):
            if n_subset == n_subsets - 1 and n_iter + 1 in checkpoints:
                record("OSEM", n_iter + 1, object, timestamp() - self.start)
            return object

    # Separate likelihoods, but identical data, scatter and forward model.
    osem = OSEM(PoissonLogLikelihood(system_matrix, photopeak, additive_term=scatter),
                object_initial=initial.clone())
    osem(n_iters=checkpoints[-1], n_subsets=n_subsets, callback=RecordOSEM())
    # OSEM sets subsets on the shared system. Explicitly restore full-data mode.
    system_matrix.set_n_subsets(1)
    for method, diagonal in (("CGLS", None), ("PCGLS", preconditioner)):
        for count in checkpoints:
            algorithm = CGLS(NegativeMSELikelihood(system_matrix, photopeak, additive_term=scatter),
                             object_initial=initial.clone(), preconditioner=diagonal)
            start = timestamp()
            image = algorithm(count, rtol=0)
            record(method, count, image, timestamp() - start)
    return result


@torch.no_grad()
def adjoint_discrepancy(system_matrix, object_shape: tuple[int, ...],
                        projection_shape: tuple[int, ...], device, seed: int = 730) -> float:
    """Check the actual projection/back-projection pair with signed test vectors.

    Args:
        system_matrix (SystemMatrix): Reconstructing operator.
        object_shape (tuple[int, ...]): Object shape, in voxels.
        projection_shape (tuple[int, ...]): Projection shape, in bins.
        device (torch.device): Device on which to construct the test vectors.
        seed (int): Deterministic CPU generator seed.

    Returns:
        float: Absolute inner-product disagreement relative to the larger
        inner-product magnitude, dimensionless.
    """
    import pytomography
    generator = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(object_shape, generator=generator, dtype=pytomography.dtype).to(device)
    y = torch.randn(projection_shape, generator=generator, dtype=pytomography.dtype).to(device)
    hx = system_matrix.forward(x)
    hty = system_matrix.backward(y)
    left = float((hx * y.to(hx.device)).double().sum())
    right = float((x.to(hty.device) * hty).double().sum())
    return abs(left-right) / max(abs(left), abs(right), 1e-12)


def paired_contrasts(rows: Sequence[dict]) -> list[dict]:
    """Compare method errors to OSEM using exactly the same independent acquisitions.

    The paired mean signed and absolute percentage errors are method minus
    OSEM, so negative absolute error difference favours the alternative.
    A 95% paired percentile bootstrap interval for absolute error differences
    is reported only for at least eight pairs (otherwise None). Missing,
    duplicate, mismatched seeds or differing observed counts are errors.

    Args:
        rows (Sequence[dict]): Per-acquisition ROI results in relative concentration units.

    Returns:
        list[dict]: Per-case/count/iteration/region/method paired contrasts.
    """
    keys = ("case", "fraction", "iteration", "region")
    groups = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        key = tuple(row[k] for k in keys)
        existing = groups[key][row["method"]]
        if row["seed"] in existing:
            raise ValueError(f"duplicate paired seed in {key}")
        existing[row["seed"]] = row
    output = []
    rng = np.random.default_rng(762)
    for key, methods in sorted(groups.items()):
        reference = methods.get("OSEM")
        if not reference:
            raise ValueError(f"missing OSEM group {key}")
        for method, alternative in sorted(methods.items()):
            if method == "OSEM":
                continue
            if alternative.keys() != reference.keys():
                raise ValueError(f"unmatched realisations in {key}, {method}")
            errors = []
            base_errors = []
            for seed in sorted(reference):
                a, b = alternative[seed], reference[seed]
                if a["truth"] != b["truth"] or a["truth"] <= 0 or a["observed_peak_counts"] != b["observed_peak_counts"]:
                    raise ValueError(f"mismatched paired acquisition in {key}, {seed}")
                errors.append(100*(a["mean"]/a["truth"]-1))
                base_errors.append(100*(b["mean"]/b["truth"]-1))
            errors, base_errors = np.asarray(errors), np.asarray(base_errors)
            difference = np.abs(errors) - np.abs(base_errors)
            interval = None
            if len(difference) >= 8:
                samples = rng.integers(0, len(difference), size=(2000, len(difference)))
                interval = np.quantile(difference[samples].mean(axis=1), [0.025, 0.975]).tolist()
            output.append(dict(zip(keys, key), method=method, n_pairs=len(errors),
                               delta_signed_error_pct=float(np.mean(errors-base_errors)),
                               delta_absolute_error_pct=float(difference.mean()),
                               delta_absolute_error_ci95_pct=interval))
    return output
