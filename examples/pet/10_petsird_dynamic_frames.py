"""Reconstruct the mMR NEMA phantom in six ten-minute frames (feature-board issue #189).

Run after installing PyTomography with PETSIRD and parallelproj 2. The existing tutorial
dataset is about 4.25 GB. Use --fetch only if you want to download it. A GPU is recommended;
the scanner normalisation tables and sinograms still need substantial host memory.

The output is a decay-corrected *relative reconstructed rate*, not a calibrated activity in
Bq. This example accounts for attenuation, detector normalisation and frame-specific randoms
like the static PETSIRD tutorial's first reconstruction. It does not correct scatter or
measure acquisition live time. See the static tutorial for full scatter correction.

Data: Thomas BA, Sanderson T. doi:10.5281/zenodo.1304454; PETSIRD conversion:
doi:10.5281/zenodo.23898949.
"""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytomography
import torch
from pytomography import datasets, io
from pytomography.algorithms import OSEM
from pytomography.likelihoods import PoissonLogLikelihood
from pytomography.metadata import ObjectMeta
from pytomography.metadata.PET import PETLMProjMeta
from pytomography.projectors.PET import PETLMSystemMatrix
from pytomography.transforms.shared import GaussianFilter

DATASET = "PET/PETSIRD-mMR-NEMA"
# F-18, 109.77 minutes (IAEA SSG-26, Appendix II); converted to seconds.
HALF_LIFE = 109.77 * 60.
REGIONS = ("sphere_10mm", "sphere_13mm", "sphere_17mm", "sphere_22mm",
           "sphere_28mm", "sphere_37mm", "background")


def reconstruct_frame(frame, attenuation, iterations, subsets):
    """Return one frame's integrated reconstructed counts on CPU, or None if no usable prompts."""
    source = frame.proj_meta
    prompts = io.PET.remove_events_outside(frame.events, source.info, frame.object_meta)
    if len(prompts) == 0:
        return None
    if len(prompts) < subsets:
        raise ValueError("frame has fewer usable prompts than subsets")
    meta = PETLMProjMeta(prompts, source.info, scanner_LUT=source.scanner_lut,
                         tof_meta=source.tof_meta, weights_sensitivity=source.weights_sensitivity)
    matrix = PETLMSystemMatrix(frame.object_meta, meta, obj2obj_transforms=[GaussianFilter(4.)],
                               attenuation_map=attenuation, N_splits=4)
    if frame.delayeds is None:
        raise ValueError("frame-specific randoms require delayed coincidences")
    if len(frame.delayeds):
        # Per-frame randoms, not a whole-scan sinogram reused for each frame.
        random_sino = io.PET.listmode_to_sinogram(frame.delayeds, source.info)
        random_sino = io.PET.smooth_randoms_sinogram(
            random_sino, source.info, fwhm_r=20., fwhm_theta=7., fwhm_z=40.)
        sensitivity = matrix._compute_sensitivity_projection(all_ids=False).to(pytomography.device)
        randoms = io.PET.sinogram_to_listmode(meta.detector_ids, random_sino, source.info).to(pytomography.device)
        randoms.div_(sensitivity).nan_to_num_(nan=0., posinf=0., neginf=0.)
        del random_sino, sensitivity
    else:
        randoms = torch.zeros(len(prompts), dtype=pytomography.dtype, device=pytomography.device)
    likelihood = PoissonLogLikelihood(matrix, additive_term=randoms)
    print(matrix.estimate_memory(n_subsets=subsets, held={"additive term": likelihood.additive_term}))
    return OSEM(likelihood)(n_iters=iterations, n_subsets=subsets).detach().cpu()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="download and check the public tutorial data")
    parser.add_argument("--output", type=Path, help="output directory (default: tutorial output folder)")
    parser.add_argument("--ram-gb", type=float, default=25., help="memory budget in GB")
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--subsets", type=int, default=21)
    args = parser.parse_args()
    if args.iterations <= 0 or args.subsets <= 0:
        parser.error("iterations and subsets must be positive")
    pytomography.set_memory_budget(args.ram_gb)
    if args.fetch:
        datasets.fetch(DATASET)
    folder = datasets.data_dir() / DATASET
    required = ("mMR_NEMA_norm.petsird", "20170809_NEMA_MUMAP_UCL.v.hdr", "petsird_mmr_nema_rois.seg.nrrd")
    if not all((folder / name).is_file() for name in required):
        parser.error("tutorial data missing; supply PYTOMOGRAPHY_DATA or rerun with --fetch")
    output = args.output or datasets.output_dir(DATASET) / "dynamic_frames"
    output.mkdir(parents=True, exist_ok=True)
    grid = ObjectMeta(dr=(2.08626, 2.08626, 2.03125), shape=(200, 200, 127))
    attenuation = masks = None
    rows = []
    for frame in io.PET.iter_petsird_frames(
            folder / required[0], np.arange(7) * 600., object_meta=grid,
            include_delayeds=True, half_life=HALF_LIFE, reference_time=0.):
        if attenuation is None:
            attenuation = io.attenuation_map(folder / required[1], frame.object_meta)
            regions = io.load_mask(folder / required[2])
            masks = {label: regions.on(frame.object_meta, label=label, threshold=0.5).cpu().bool()
                     for label in REGIONS}
            if any(not mask.any() for mask in masks.values()):
                raise ValueError("at least one ROI has no voxels on the reconstruction grid")
        print(f"Frame [{frame.start:.0f}, {frame.stop:.0f}) s: {len(frame.events):,} prompts, "
              f"{len(frame.delayeds):,} delayeds; decay factor {frame.decay_factor:.6f}")
        image = reconstruct_frame(frame, attenuation, args.iterations, args.subsets)
        for label, mask in masks.items():
            rate = float(image[mask].mean()) / frame.duration if image is not None else float("nan")
            rows.append({"start": frame.start, "stop": frame.stop, "midpoint": frame.midpoint,
                         "region": label, "prompts": len(frame.events), "delayeds": len(frame.delayeds),
                         "decay_factor": frame.decay_factor, "mean_rate": rate,
                         "decay_corrected_mean_rate": rate * frame.decay_factor})
        # Don't retain frame events or image across requests.
        del image, frame
    with (output / "roi_time_activity.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fig, (raw_ax, corr_ax) = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for label in REGIONS:
        region = [r for r in rows if r["region"] == label]
        time = [r["midpoint"] / 60. for r in region]
        raw_ax.plot(time, [r["mean_rate"] for r in region], ".-", label=label)
        corr_ax.plot(time, [r["decay_corrected_mean_rate"] for r in region], ".-", label=label)
    for ax, title in ((raw_ax, "Frame-average rate"), (corr_ax, "Decay-corrected to scan start")):
        ax.set(title=title, xlabel="Frame midpoint (min)")
    raw_ax.set_ylabel("Mean reconstructed rate (relative units)")
    corr_ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output / "roi_time_activity.png", dpi=150)
    plt.close(fig)
    print(f"Saved frame ROI values and plot to {output}")


if __name__ == "__main__":
    main()
