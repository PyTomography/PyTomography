"""Monte Carlo reconstruction (Ac-225, one image or two)

Ac-225 as one image, or as two from two windows, the chain up to Bi-213 and Bi-213 onward.

Script version of the tutorial at https://pytomography.readthedocs.io/en/latest/notebooks/t_spect_mc_ac225.html
It computes and saves the results; the plots, what only they need, and the explanations are in the notebook.
Generated from the notebook by docs/tools/export_scripts.py: edit the notebook, not this file.
"""
# %% Monte Carlo reconstruction: a measured Ac-225 phantom, one image or two
from pytomography import datasets

# The tutorial data: downloaded the first time it runs (see Tutorial data in the docs)
datasets.fetch("SPECT/Ac225-NEMA-SymT2")
DATA = datasets.data_dir()  # the PYTOMOGRAPHY_DATA folder, or ~/pytomography_data
# Results go here, never into the data folder
OUTPUT = datasets.output_dir("SPECT/Ac225-NEMA-SymT2")

import os
import time
import numpy as np
import torch
import spectmc
import pytomography
from pytomography import io
from pytomography.algorithms import OSEM
from pytomography.callbacks import Callback
from pytomography.likelihoods import MonteCarloHybridSPECTPoissonLogLikelihood
from pytomography.projectors.SPECT import MonteCarloHybridSPECTSystemMatrix, MonteCarloSPECTSystemMatrix
from pytomography.transforms.SPECT import CutOffTransform
from pytomography.transforms.shared import GaussianFilter

# Memory: this tutorial peaks at about 10 GB of RAM (on Windows the GPU's memory counts as RAM too). The camera's table
# (1.5 GB), the patient and the simulated views stay on the GPU while a system matrix exists. RAM_GB changes nothing
# here: these reconstructions never split their work.
RAM_GB = 25
pytomography.set_memory_budget(RAM_GB)

# %% The sources
for name in ['Ac-225 + daughters', 'Ac-225 + daughters before Bi-213', 'Bi-213 + daughters']:
    print(spectmc.source(name).describe(), end='\n\n')

# %% The scan
path = DATA / 'SPECT' / 'Ac225-NEMA-SymT2'
file_NM = path / 'projection_data.IMA'
files_CT = [os.path.join(path / 'CT', f) for f in os.listdir(path / 'CT')]
all_projections, object_meta, proj_meta = io.SPECT.read_dicom(file_NM)
peak = {'218 keV': 0, '440 keV': 3}
projections = {name: all_projections[i] for name, i in peak.items()}
windows = {name: proj_meta.energy_windows[i] for name, i in peak.items()}
fov = CutOffTransform(io.SPECT.fov_mask(all_projections))
seconds_per_view = float(proj_meta.frame_duration[0])
voxel_mL = float(np.prod(object_meta.dr)) / 1000
for name, window in windows.items():
    print(f'{name}: {window.lower:.1f}-{window.upper:.1f} keV, {projections[name].sum():,.0f} counts')

rois = io.load_mask(path / 'ac225_nema_symt2_rois.seg.nrrd')
masks = {f'{d} mm': (rois.on(object_meta, label=f'sphere_{d}mm') > 0.5).cpu().numpy() for d in (60, 37)}
masks['background'] = (rois.on(object_meta, label='background') > 0.5).cpu().numpy()

# %% The problems: sources × windows
camera = dict(collimator=io.SPECT.collimator('SY-HE'),       # the Symbia's high energy collimator
              detector=io.SPECT.detector('NaI-9.5mm'),
              camera=io.SPECT.camera('Siemens Symbia T'))
patient = dict(attenuation_map=io.attenuation_map(files_CT, object_meta, energy=140.5), attenuation_map_energy=140.5)

PROBLEMS = {  # name: (sources, windows)
    '440 keV': (['Ac-225 + daughters'], ['440 keV']),
    '218 keV': (['Ac-225 + daughters'], ['218 keV']),
    '218 + 440 keV': (['Ac-225 + daughters'], ['218 keV', '440 keV']),
    'two images': (['Ac-225 + daughters before Bi-213', 'Bi-213 + daughters'], ['218 keV', '440 keV']),
}
ITERATIONS = {'hybrid': 100, 'full': 400}
N_SUBSETS = 3
SYSTEM_MATRIX = {'hybrid': MonteCarloHybridSPECTSystemMatrix, 'full': MonteCarloSPECTSystemMatrix}

class EveryTenthIteration(Callback):
    """Keeps the image at the end of every tenth iteration."""
    def __init__(self, n_subsets):
        self.n_subsets, self.images = n_subsets, []

    def run(self, object, n_iter, n_subset):
        if n_subset == self.n_subsets - 1 and (n_iter + 1) % 10 == 0:
            self.images.append(object.cpu().clone())
        return object

images, timing = {}, {}      # images: every tenth iteration, [saved iteration, source, x, y, z] in kBq/mL
for method, SystemMatrix in SYSTEM_MATRIX.items():
    for problem, (sources, used) in PROBLEMS.items():
        name = f'{method}, {problem}'
        system_matrix = SystemMatrix(object_meta, proj_meta, sources, windows=[windows[w] for w in used],
                                     **patient, **camera, proj2proj_transforms=[fov], n_events=2e6)
        data = torch.stack([projections[w] for w in used])            # [window, view, r, z]
        keep = EveryTenthIteration(N_SUBSETS)
        start = time.perf_counter()
        OSEM(MonteCarloHybridSPECTPoissonLogLikelihood(system_matrix, data))(
            n_iters=ITERATIONS[method], n_subsets=N_SUBSETS, callback=keep)
        timing[name] = time.perf_counter() - start
        images[name] = torch.stack(keep.images) / seconds_per_view / voxel_mL * 1000   # MBq s -> kBq/mL
        print(f'{name}: {ITERATIONS[method]} iterations in {timing[name] / 60:.1f} min')

# %% Compare
smooth = GaussianFilter(20)  # FWHM in mm
smooth.configure(object_meta, proj_meta)
smoothed = {name: torch.stack([torch.stack([smooth(s.to(pytomography.device)).cpu() for s in im]) for im in imgs])
            for name, imgs in images.items()}
background = masks['background']

def region_stats(imgs):
    """Per source: the mean in each region and the background's coefficient of variation, every saved iteration."""
    out = []
    for s in range(imgs.shape[1]):
        ims = imgs[:, s].numpy()
        out.append({'noise': [100 * im[background].std() / im[background].mean() for im in ims],
                    **{r: [im[m].mean() for im in ims] for r, m in masks.items()}})
    return out

stats = {name: region_stats(imgs) for name, imgs in smoothed.items()}
for name, per_source in stats.items():
    for s, st in zip(PROBLEMS[name.split(', ')[1]][0], per_source):
        print(f"{name:20s} {s:34s} 60/37 mm {st['60 mm'][-1]:.3f} {st['37 mm'][-1]:.3f}, background "
              f"{st['background'][-1]:.3f} kBq/mL, noise {st['noise'][-1]:4.1f} %, {timing[name] / 60:.1f} min")

ONE_IMAGE = ['440 keV', '218 keV', '218 + 440 keV']

def value_at(s, region, noise):
    """The mean in ``region`` where a reconstruction's noise reaches ``noise``, linear between saved iterations."""
    n, r = np.asarray(s['noise']), np.asarray(s[region])
    i = int(np.argmax(n >= noise))
    return r[0] if i == 0 else r[i - 1] + (r[i] - r[i - 1]) * (noise - n[i - 1]) / (n[i] - n[i - 1])

noise = 0.99 * min(stats[f'{m}, {p}'][0]['noise'][-1] for m in SYSTEM_MATRIX for p in ONE_IMAGE)
print(f'mean in the 37 mm sphere where the noise reaches {noise:.0f} %:')
for problem in ONE_IMAGE:
    print(f"  {problem:14s} hybrid {value_at(stats['hybrid, ' + problem][0], '37 mm', noise):.3f}, "
          f"full Monte Carlo {value_at(stats['full, ' + problem][0], '37 mm', noise):.3f} kBq/mL")

# %% Save the images
final = {}
for name, imgs in images.items():
    sources = PROBLEMS[name.split(', ')[1]][0]
    for s, source in enumerate(sources):
        final[name if len(sources) == 1 else f'{name}, {source}'] = imgs[-1, s]       # kBq/mL
for name, image in final.items():
    folder = name.replace(', ', '_').replace(' + ', '+').replace(' ', '')
    io.save_dicom(image * 1000, OUTPUT / 't_spect_mc_ac225' / folder, object_meta, reference=file_NM, units='Bq/mL',
                  series_description=f'Monte Carlo OSEM, {name}', overwrite=True)
