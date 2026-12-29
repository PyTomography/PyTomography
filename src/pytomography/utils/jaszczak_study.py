"""Reproducible count-level comparison on the archived SIMIND three-sphere phantom.

This is research evaluation, not clinical or dosimetry guidance.
"""
from __future__ import annotations

from pathlib import Path
import json
import re

import numpy as np
import torch
from scipy import ndimage

from pytomography.utils.bias_noise import (adjoint_discrepancy, paired_contrasts,
                                           reconstruct_checkpoints, sample_windows, summarize_ensemble)

# Source-map centres published in docs/tools/make_roi_masks.py, in the 128^3 grid.
SPHERES = {72: (63.5, 75.45, 63.5), 40: (73.82, 57.5, 63.5), 20: (53.2, 57.5, 63.5)}
TRUTH = {**{f"sphere_{d}": 1.0 for d in SPHERES}, "background": 0.1}


def source_rows(path: Path) -> dict[str, float]:
    """Read the simulated source volumes in mL from a SIMIND results.res file."""
    text = path.read_text(errors="replace")
    block = text.split("MULTIPLE SOURCE CONFIGURATION", 1)[1].split("-----", 1)[0]
    rows = re.findall(r"^\s+(\d+|BKG)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", block, re.M)
    if len(rows) != 4 or {r[0] for r in rows} != {"1", "2", "3", "BKG"}:
        raise ValueError(f"{path}: expected the three-sphere simulation, not the six-sphere SYME simulation")
    # SIMIND publishes the relative concentrations (1 and 0.1) independently of projections.
    if any(not np.isclose(float(r[3]), 0.1 if r[0] == "BKG" else 1.0) for r in rows):
        raise ValueError(f"{path}: unexpected source-to-background ratio")
    return {r[0]: float(r[1]) for r in rows}


def sphere_fraction(shape: tuple[int, ...], spacing: tuple[float, ...], centre: tuple[float, ...],
                    diameter: float, oversample: int = 4) -> np.ndarray:
    """Fractional volume of a sphere on the reconstruction grid by subvoxel quadrature.

    Args:
        shape (tuple[int, ...]): Image voxel dimensions (Lx, Ly, Lz).
        spacing (tuple[float, ...]): Voxel widths in mm.
        centre (tuple[float, ...]): Sphere centre in voxel indices.
        diameter (float): Sphere diameter in mm.
        oversample (int): Quadrature samples per voxel axis.

    Returns:
        np.ndarray: Floating-point volume fractions in [0,1], shape (Lx,Ly,Lz).
    """
    spacing = np.asarray(spacing, dtype=float)
    centre = np.asarray(centre, dtype=float)
    radius = diameter / 2
    lo = np.maximum(0, np.floor(centre - radius / spacing - 0.5).astype(int))
    hi = np.minimum(shape, np.ceil(centre + radius / spacing + 0.5).astype(int) + 1)
    fine = [((np.arange(l * oversample, h * oversample) + 0.5) / oversample - 0.5 - c) * step
            for l, h, c, step in zip(lo, hi, centre, spacing)]
    x, y, z = np.ix_(*fine)
    inside = (x*x + y*y + z*z <= radius*radius)
    dims = [s for n in hi - lo for s in (n, oversample)]
    fractional = inside.reshape(dims).mean(axis=(1, 3, 5))
    volume = np.zeros(shape, dtype=np.float32)
    volume[tuple(slice(l, h) for l, h in zip(lo, hi))] = fractional
    return volume


def three_sphere_truth(object_meta, attenuation: torch.Tensor, results: Path):
    """Build truth and ROI masks for the published three-sphere SIMIND geometry.

    Args:
        object_meta (SPECTObjectMeta): Native 128^3 grid with 4.8 mm spacing in scanner frame.
        attenuation (torch.Tensor): Attenuation map on this grid, in 1/mm, on any device.
        results (Path): SIMIND results.res with source volumes and concentrations.

    Returns:
        tuple: Relative concentration image [128,128,128], boolean ROI masks of
        this shape on attenuation.device, and measured sphere volumes in mL.
    """
    if tuple(object_meta.shape) != (128, 128, 128) or not np.allclose(object_meta.dr, 4.8):
        raise ValueError("three-sphere coordinates are defined on the native 128^3 / 4.8 mm grid")
    rows = source_rows(results)
    water = attenuation.detach().cpu().numpy() > float(attenuation.max()) * 0.5
    occupancy = np.zeros(object_meta.shape, dtype=np.float32)
    masks, volumes = {}, {}
    for source, (diameter, centre) in enumerate(SPHERES.items(), 1):
        occupancy_i = sphere_fraction(object_meta.shape, object_meta.dr, centre, diameter)
        name = f"sphere_{diameter}"
        volume = float(occupancy_i.sum() * np.prod(object_meta.dr) / 1000)
        if not np.isclose(volume, rows[str(source)], rtol=0.02):
            raise ValueError(f"{name}: geometry volume {volume:.4f} mL differs from SIMIND source volume")
        volumes[name] = volume
        masks[name] = torch.from_numpy(occupancy_i > 0.5).to(attenuation.device)
        occupancy += occupancy_i
    if float(occupancy.max()) > 1 or np.any((occupancy > 0.5) & ~water):
        raise ValueError("sphere geometry overlaps or falls outside phantom")
    background = ((ndimage.distance_transform_edt(water, sampling=object_meta.dr) >= 15)
                  & (ndimage.distance_transform_edt(occupancy == 0, sampling=object_meta.dr) >= 15))
    masks["background"] = torch.from_numpy(background).to(attenuation.device)
    image = np.asarray(water, dtype=np.float32)*0.1 + occupancy*0.9
    return torch.from_numpy(image).to(attenuation.device), masks, volumes


def prepare_case(folder: Path, case: str, view_stride: int = 1, grid_factor: int = 1):
    """Read the two tutorial-based acquisitions and common matched Gaussian projection model.

    Args:
        folder (Path): Folder returned by datasets.fetch("SPECT/SIMIND-Jaszak").
        case (str): 'Lu177' or 'Ac225' (secular-equilibrium daughters).
        view_stride (int): Keep every kth view, 1 for all. Larger values are CPU
            reduced-view tests, not full-data research results.
        grid_factor (int): Native pixel and voxel reduction factor (1 or 2).
            2 is solely for a reduced-grid CPU workflow test.

    Returns:
        tuple: System matrix, expected three-window counts [W,theta,r,z],
        scatter callable (counts to counts), relative truth volume, ROI
        masks, volume record and acquisition metadata.
    """
    from pytomography import io
    from pytomography.projectors.SPECT import SPECTSystemMatrix
    from pytomography.transforms.SPECT import SPECTAttenuationTransform, SPECTPSFTransform

    if view_stride < 1 or grid_factor not in (1, 2):
        raise ValueError("view_stride must be positive, grid_factor must be 1 or 2")
    if case == "Lu177":
        # Match the three-sphere Monte-Carlo tutorial's source geometry and 15 s exposure.
        # Window 5 is 208-keV peak, 4 and 6 side windows.
        isotope = folder / "lu177"
        headers = [str(isotope / f"tot_w{i}.h00") for i in (5, 4, 6)]
        expected, object_meta, meta = io.SPECT.read_simind(headers)
        expected *= 15
        psf_path = headers[0]
        energy = 208.
        attenuation_path = folder / "attenuation_maps" / "amap208.hct"
        smooth = 0.
    elif case == "Ac225":
        # Same isotope mix, windows and exposure factors as t_ac225_simind_recon.
        isotopes = ("ac225", "bi213", "fr221", "tl209")
        ratios = (1., 1., 1., 0.0209)
        isotope = folder / "ac225"
        headers = [[str(folder / source / f"tot_w{i}.h00") for source in isotopes] for i in (10, 11, 14)]
        expected, object_meta, meta = io.SPECT.read_simind(headers, weights=[10*r for r in ratios])
        expected *= 150
        psf_path = headers[0][1]  # Bi-213 440 keV line
        energy = 440.
        attenuation_path = folder / "attenuation_maps" / "amap440.hct"
        smooth = 11.8
        for name in isotopes:
            if source_rows(folder / name / "results.res") != source_rows(isotope / "results.res"):
                raise ValueError(f"{name}: source volumes differ from parent Ac-225")
    else:
        raise ValueError(f"unknown case {case}")
    native_views = meta.num_projections
    attenuation = io.attenuation_map(attenuation_path, object_meta, energy=energy, layout="mu")
    truth, masks, volumes = three_sphere_truth(object_meta, attenuation, isotope / "results.res")
    if view_stride > 1 or grid_factor > 1:
        from pytomography.io.SPECT.shared import subsample_projections, subsample_amap
        expected = torch.stack([subsample_projections(window, grid_factor, view_stride) for window in expected])
        meta = meta.subsample(grid_factor, view_stride)
        if grid_factor > 1:
            attenuation = subsample_amap(attenuation, grid_factor)
            truth = subsample_amap(truth, grid_factor)
            masks = {name: subsample_amap(mask.float(), grid_factor) > 0.5
                     for name, mask in masks.items()}
            if any(not bool(mask.any()) for mask in masks.values()):
                raise ValueError("subsampled ROI is empty; use native grid")
            object_meta = object_meta.subsample(grid_factor)
    system = SPECTSystemMatrix(object_meta=object_meta, proj_meta=meta,
                               obj2obj_transforms=[SPECTAttenuationTransform(attenuation),
                                                   SPECTPSFTransform(io.SPECT.simind_psf(psf_path, photon_energy=energy))],
                               proj2proj_transforms=[])
    def scatter(windows):
        return io.SPECT.energy_window_scatter(windows, meta, peak=0, lower=1, upper=2,
                                              fwhm_r=smooth, fwhm_z=smooth)
    info = dict(case=case, peak_energy_keV=energy, native_views=native_views,
                used_views=meta.num_projections, grid_factor=grid_factor,
                used_shape=list(object_meta.shape), expected_peak_counts=float(expected[0].sum()),
                source_volumes_mL=source_rows(isotope / "results.res"),
                quadrature_volumes_mL=volumes,
                roi_voxels={k: int(v.sum()) for k, v in masks.items()})
    return system, expected, scatter, truth, masks, info


@torch.no_grad()
def run_case(folder: Path, case: str, fractions=(1., .3, .1, .03, .01),
             repeats: int = 24, iterations=(1, 2, 4, 8, 16, 32), n_subsets: int = 8,
             view_stride: int = 1, base_seed: int = 2901, on_result=None, grid_factor: int = 1,
             on_setup=None, reference_peak_counts: float | None = None):
    """Run deterministic independently sampled acquisitions shared by all methods.

    Args:
        folder (Path): Public tutorial data folder.
        case (str): Lu177 or Ac225.
        fractions (Sequence[float]): Fractions of the reference exposure.
        repeats (int): Independent realisations per level.
        iterations (Sequence[int]): Full-iteration checkpoints.
        n_subsets (int): OSEM subset count.
        view_stride (int): 1 for all native views; higher is pilot-only.
        base_seed (int): Initial reproducible seed.
        on_result (callable, optional): Called with each completed paired acquisition's rows.
        grid_factor (int): 1 for native grid, 2 for a reduced-grid pilot.
        on_setup (callable, optional): Called with geometry and calibration once ready.
        reference_peak_counts (float | None): Optional matched reference photopeak
            count total over the views actually used. Defaults to the tutorial
            reference exposures, which differ between isotopes.

    Returns:
        tuple[list[dict],dict]: Per-seed results and provenance/geometry metadata.
    """
    if repeats < 1 or len(set(fractions)) != len(fractions):
        raise ValueError("positive repeats and distinct count levels required")
    system, expected, scatter, truth, masks, info = prepare_case(folder, case, view_stride, grid_factor)
    info["tutorial_reference_peak_counts"] = float(expected[0].sum())
    if reference_peak_counts is not None:
        if (not np.isfinite(reference_peak_counts) or reference_peak_counts <= 0
                or info["tutorial_reference_peak_counts"] <= 0):
            raise ValueError("matched reference count target must be finite and positive")
        expected = expected * (reference_peak_counts / info["tutorial_reference_peak_counts"])
    info["expected_peak_counts"] = float(expected[0].sum())
    info["matched_reference_peak_counts"] = reference_peak_counts
    if n_subsets > system.proj_meta.num_projections:
        raise ValueError("subsets cannot exceed acquired views")
    adjoint_error = adjoint_discrepancy(system, tuple(truth.shape), tuple(expected[0].shape), truth.device)
    if not np.isfinite(adjoint_error) or adjoint_error > 1e-4:
        raise ValueError(f"forward/backprojection pair is not an adequate adjoint: {adjoint_error:.4g}")
    info["adjoint_relative_discrepancy"] = adjoint_error
    # Compute one fixed calibration from noiseless reference projections on the known geometry.
    # Unlike rescaling every reconstruction by its own sum, this cannot remove ensemble noise
    # or a method's total-activity bias. It is a simulation calibration, not scanner metrology.
    primary_sum = float((expected[0] - scatter(expected)).sum())
    projected_truth = system.forward(truth)
    truth_sum = float(projected_truth.sum())
    if not np.isfinite(primary_sum) or primary_sum <= 0 or not np.isfinite(truth_sum) or truth_sum <= 0:
        raise ValueError("nonpositive noiseless calibration")
    calibration = primary_sum / truth_sum
    ones = torch.ones_like(truth)
    diagonal = system.backward(system.forward(ones))
    # Positive floor relative to the largest diagonal surrogate; no zero/negative inverse.
    preconditioner = 1 / diagonal.clamp(min=max(float(diagonal.max())*1e-6, 1e-12))
    info.update(calibration=calibration, expected_primary_counts=primary_sum,
                repeats=repeats, iterations=list(iterations), fractions=list(fractions),
                n_subsets=n_subsets, view_stride=view_stride, base_seed=base_seed,
                model="parallel-hole Gaussian PSF + attenuation + TEW scatter")
    if on_setup:
        on_setup(info)
    rows = []
    for j, frac in enumerate(fractions):
        for k in range(repeats):
            # Different seeds across count levels; common noisy windows for all methods.
            seed = base_seed + j*100000 + k + (10000000 if case == "Ac225" else 0)
            noisy = sample_windows(expected, frac, seed)
            additive = scatter(noisy)
            initial = system._get_object_initial(truth.device)*calibration*frac*0.1
            paired = reconstruct_checkpoints(system, noisy[0], additive, initial,
                                             iterations, n_subsets, masks, 1/(calibration*frac),
                                             preconditioner)
            for row in paired:
                row.update(case=case, fraction=frac, seed=seed, truth=TRUTH[row["region"]],
                           observed_peak_counts=int(noisy[0].sum()), subsets=n_subsets)
            rows.extend(paired)
            if on_result:
                on_result(paired)
    return rows, info


def plot_summary(summary: list[dict], output: Path) -> None:
    """Save count-dependence and bias-noise figures from actual aggregate results."""
    import matplotlib.pyplot as plt

    for case in sorted({r["case"] for r in summary}):
        rows = [r for r in summary if r["case"] == case]
        methods = sorted({r["method"] for r in rows})
        regions = list(dict.fromkeys(TRUTH))
        checkpoint = max(r["iteration"] for r in rows)
        fig, axes = plt.subplots(2, len(regions), figsize=(14, 6), squeeze=False,
                                 layout="constrained")
        for c, region in enumerate(regions):
            for method in methods:
                group = sorted((r for r in rows if r["method"] == method and
                                r["region"] == region and r["iteration"] == checkpoint),
                               key=lambda x: x["fraction"])
                if not group:
                    continue
                x = [100*r["fraction"] for r in group]
                axes[0,c].plot(x, [r["bias_pct"] for r in group], "o-", label=method)
                axes[1,c].plot(x, [r["ensemble_noise_pct"] if r["ensemble_noise_pct"] is not None
                                     else np.nan for r in group], "o-", label=method)
            axes[0,c].set_title(region.replace("_", " "))
            axes[0,c].axhline(0, color="0.6", lw=0.7)
            for ax in axes[:,c]:
                ax.set_xscale("log")
                ax.grid(alpha=0.2)
            axes[1,c].set_xlabel("Reference counts (%)")
        axes[0,0].set_ylabel("ROI mean bias (%)")
        axes[1,0].set_ylabel("Ensemble noise (%)")
        axes[0,0].legend()
        fig.suptitle(f"{case}: checkpoint {checkpoint}, not a clinical validation")
        fig.savefig(output / f"{case}_count_dependence.png", dpi=160)
        plt.close(fig)

        fig, axes = plt.subplots(1, len(regions), figsize=(15, 3.8), squeeze=False,
                                 layout="constrained")
        for c, region in enumerate(regions):
            for method in methods:
                for fraction in sorted({r["fraction"] for r in rows}):
                    group = sorted((r for r in rows if r["method"] == method and
                                    r["region"] == region and r["fraction"] == fraction and
                                    r["ensemble_noise_pct"] is not None),
                                   key=lambda x: x["iteration"])
                    if group:
                        axes[0,c].plot([r["ensemble_noise_pct"] for r in group],
                                       [r["bias_pct"] for r in group], "o-",
                                       label=f"{method} / {100*fraction:g}%")
            axes[0,c].set(title=region.replace("_", " "), xlabel="Ensemble noise (%)")
            axes[0,c].axhline(0, color="0.6", lw=0.7)
            axes[0,c].grid(alpha=0.2)
        axes[0,0].set_ylabel("ROI mean bias (%)")
        axes[0,-1].legend(fontsize=6)
        fig.suptitle(f"{case}: bias/noise trajectories across full-iteration checkpoints")
        fig.savefig(output / f"{case}_bias_noise.png", dpi=160)
        plt.close(fig)


def main(argv=None):
    """Command-line entry point for the reproducible simulation study."""
    import argparse
    import hashlib
    import platform
    import pytomography
    from pytomography import datasets

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Existing SIMIND-Jaszak folder; default fetches the public archive")
    parser.add_argument("--output", type=Path, required=True, help="New results directory (must not already exist)")
    parser.add_argument("--cases", nargs="+", choices=("Lu177", "Ac225"), default=["Lu177", "Ac225"])
    parser.add_argument("--fractions", nargs="+", type=float, default=[1., .3, .1, .03, .01])
    parser.add_argument("--repeats", type=int, default=24)
    parser.add_argument("--iterations", nargs="+", type=int, default=[1, 2, 4, 8, 16, 32])
    parser.add_argument("--subsets", type=int, default=8)
    parser.add_argument("--view-stride", type=int, default=1, help="1 = all views; >1 reduced-view pilot only")
    parser.add_argument("--grid-factor", type=int, choices=(1, 2), default=1, help="2 = coarse workflow pilot")
    parser.add_argument("--base-seed", type=int, default=2901)
    parser.add_argument("--reference-peak-counts", type=float,
                        help="Optional matched expected peak count total across cases")
    args = parser.parse_args(argv)
    folder = args.data if args.data else datasets.fetch("SPECT/SIMIND-Jaszak")
    if args.output.exists():
        raise FileExistsError(f"{args.output} exists; choose a new output directory")
    args.output.mkdir(parents=True)

    # Pinned archive and per-member SHA256: no private data, no image exports.
    used = {}
    for d in ("lu177", "ac225", "bi213", "fr221", "tl209", "attenuation_maps", "lu177_SYME_jaszak"):
        for file in sorted((folder / d).glob("*")):
            if file.name == "results.res" or file.name in {f"tot_w{i}.{ext}" for i in (4, 5, 6, 10, 11, 14)
                                                          for ext in ("a00", "h00")} or file.name in {
                f"amap{i}.{ext}" for i in (208, 440) for ext in ("hct", "ict")}:
                with file.open("rb") as f:
                    digest = hashlib.sha256()
                    for chunk in iter(lambda: f.read(1 << 20), b""):
                        digest.update(chunk)
                    used[str(file.relative_to(folder))] = digest.hexdigest()
    provenance = dict(dataset="SPECT/SIMIND-Jaszak", doi="10.5281/zenodo.15314460",
                      licence="CC BY 4.0", pytomography=pytomography.__version__,
                      torch=torch.__version__, python=platform.python_version(),
                      device=str(pytomography.device), files=used,
                      args={k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()})
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2))
    all_rows = []
    with (args.output / "raw.jsonl").open("w", buffering=1) as stream:
        def save(rows):
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            print(rows[0]["case"], rows[0]["fraction"], rows[0]["seed"], "paired acquisition finished", flush=True)
        def setup(info):
            case = info["case"]
            (args.output / f"{case}_geometry.json").write_text(json.dumps(info, indent=2))
            print(case, "geometry and fixed calibration ready", flush=True)

        for case in args.cases:
            rows, info = run_case(folder, case, args.fractions, args.repeats, args.iterations,
                                  args.subsets, args.view_stride, args.base_seed, save,
                                  args.grid_factor, setup, args.reference_peak_counts)
            all_rows.extend(rows)
    summary = summarize_ensemble(all_rows)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    (args.output / "paired_contrasts.json").write_text(json.dumps(paired_contrasts(all_rows), indent=2, allow_nan=False))
    plot_summary(summary, args.output)


if __name__ == "__main__":
    main()
