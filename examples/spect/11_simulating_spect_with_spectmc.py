"""Simulating SPECT with spectmc

spectmc on its own, like SIMIND, a real CT as the patient - projections, energy spectra, the camera's angular response and PSFs.

Script version of the tutorial at https://pytomography.readthedocs.io/en/latest/notebooks/t_spectmc_simulation.html
It computes and saves the results; the plots, what only they need, and the explanations are in the notebook.
Generated from the notebook by docs/tools/export_scripts.py: edit the notebook, not this file.
"""
from pytomography import datasets

# The tutorial data: downloaded the first time it runs (see Tutorial data in the docs)
datasets.fetch("SPECT/Lu177-NEMA-SymT2")
DATA = datasets.data_dir()  # the PYTOMOGRAPHY_DATA folder, or ~/pytomography_data
# Results go here, never into the data folder
OUTPUT = datasets.output_dir("SPECT/Lu177-NEMA-SymT2")

import os
import time
import numpy as np
import spectmc
import pytomography
from pytomography import io

# Memory: this tutorial peaks at about 8 GB of RAM (on Windows the GPU's memory counts as RAM too): a simulator keeps
# its camera's response table on the GPU (2.4 GB for six windows here) until it is closed. RAM_GB changes nothing here.
RAM_GB = 25
pytomography.set_memory_budget(RAM_GB)

# %% The camera
camera = spectmc.Camera(
    spectmc.Collimator(hole_diameter_mm=2.94, septal_thickness_mm=1.14, hole_length_mm=40.64),   # lead, hexagonal holes
    crystal_mm=9.525,                                                   # NaI(Tl) behind 1 mm of aluminium
    energy_resolution=spectmc.energy_resolution(-0.534, 0.946, 0.006),  # FWHM(E) = a + b sqrt(E + c E^2), keV
    intrinsic_fwhm_mm=3.8,                                              # at 140 keV
)
print(camera)

# %% The patient: a real CT
path = DATA / 'SPECT' / 'Lu177-NEMA-SymT2'
files_CT = [os.path.join(path / 'CT', f) for f in os.listdir(path / 'CT')]
_, object_meta, proj_meta = io.SPECT.read_dicom(path / 'projection_data.dcm')     # the grid, and the scan's windows
mu = io.attenuation_map(files_CT, object_meta, energy=140.5).cpu().numpy()       # 1/mm at 140.5 keV
density = np.maximum(mu / (spectmc.mass_attenuation('water', 140.5) / 10), 0.0012) # g/cm3, air where the CT is empty
voxel_mm = float(object_meta.dx)
print(f'grid {density.shape} of {voxel_mm:.2f} mm, densities up to {density.max():.2f} g/cm3')

# %% The activity
rois = io.load_mask(path / 'lu177_nema_symt2_rois.seg.nrrd')
sphere = sum(rois.on(object_meta, label=f'sphere_{d}mm') for d in (37, 28, 22, 17, 13, 10)).cpu().numpy()
water = density > 0.5
kBq_per_mL = 60 * water * (1 - sphere) + 600 * sphere
voxel_mL = (voxel_mm / 10) ** 3
seconds_per_view = 15
decays = kBq_per_mL * 1e3 * voxel_mL * seconds_per_view       # decays in each voxel during one view
print(f'{kBq_per_mL.sum() * voxel_mL / 1e3:.0f} MBq of Lu-177 in the phantom')

# %% The acquisition
windows = [(w.lower, w.upper) for w in proj_meta.energy_windows]      # keV
angles_deg = np.arange(0.0, 360.0, 3.75)                               # 96 views
radii_mm = np.full(angles_deg.size, 260.0)                            # the axis to the collimator's face
simulator = spectmc.Simulator(camera, sources=['Lu-177'], windows=windows, angles_deg=angles_deg,
                              radii_mm=radii_mm, density=density, voxel_mm=voxel_mm)
print(simulator)

start = time.perf_counter()
expected, scattered = simulator.project(decays[None], histories_per_view=2e7, return_scatter=True)  # [window, view, r, z]
print(f'{2e7 * angles_deg.size:.1e} photons simulated in {time.perf_counter() - start:.1f} s')
counts = np.random.default_rng(0).poisson(expected)                    # one noisy acquisition
for (lo, hi), e, s, c in zip(windows, expected, scattered, counts):
    print(f'{lo:6.1f}-{hi:6.1f} keV: {c.sum():>10,} counts, {s.sum() / e.sum():5.1%} scattered in the patient')

# %% The energy spectrum
views = [0, 24, 48, 72]
start = time.perf_counter()
spectrum = simulator.spectrum(decays[None], histories_per_view=4e6, views=views)
print(f'spectrum in {time.perf_counter() - start:.1f} s; photons are followed down to {spectrum.cutoff_keV:.0f} keV')
for w in [3, 0]:
    print(f'{windows[w][0]:.1f}-{windows[w][1]:.1f} keV: {spectrum.in_window(windows[w]):,.0f} counts in the spectrum, '
          f'{expected[w, views].sum():,.0f} in the projections of the same views')

# %% The camera's angular response
camera_he = spectmc.Camera(
    spectmc.Collimator(hole_diameter_mm=4.0, septal_thickness_mm=2.0, hole_length_mm=59.7),
    crystal_mm=9.525, energy_resolution=spectmc.energy_resolution(-0.534, 0.946, 0.006), intrinsic_fwhm_mm=3.8)

# %% Ac-225: one chain, two sources
simulator.close()                                                   # frees its table on the GPU
ac_windows = [(196.2, 239.8), (396.0, 484.0)]
ac = spectmc.Simulator(camera_he, sources=['Ac-225 + daughters before Bi-213', 'Bi-213 + daughters'],
                       windows=ac_windows, angles_deg=angles_deg, radii_mm=radii_mm, density=density, voxel_mm=voxel_mm)
ac_decays = decays / 100                                            # 6 and 0.6 kBq/mL
start = time.perf_counter()
ac_spectrum = ac.spectrum(np.stack([ac_decays, 1.0034 * ac_decays]), histories_per_view=4e6, views=views)
print(f'spectrum in {time.perf_counter() - start:.1f} s')
for lo, hi in ac_windows:
    keep = (ac_spectrum.energy_keV >= lo) & (ac_spectrum.energy_keV < hi)
    parts = ac_spectrum.counts[:, 0, keep].sum(axis=1)
    print(f'{lo:.1f}-{hi:.1f} keV: ' + ', '.join(f'{n} {p / parts.sum():.0%}' for n, p in zip(ac_spectrum.sources, parts)))

ac.close()

# %% Save the simulation
folder = OUTPUT / 't_spectmc_simulation'
folder.mkdir(parents=True, exist_ok=True)
np.savez_compressed(folder / 'lu177_nema.npz', counts=counts, expected=expected, scattered=scattered,
                    windows_keV=np.array(windows), angles_deg=angles_deg, radii_mm=radii_mm, voxel_mm=voxel_mm,
                    spectrum_keV=spectrum.energy_keV, spectrum=spectrum.counts, spectrum_kinds=np.array(spectrum.kinds),
                    ac225_spectrum=ac_spectrum.counts, ac225_sources=np.array(ac_spectrum.sources))
print(sorted(p.name for p in folder.iterdir()))
