"""Simulating SPECT with spectmc

spectmc on its own, like SIMIND, a real CT as the patient - energy spectra, projections photon by photon and their components, then the camera's ARF and a whole acquisition.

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
# its camera's ARF on the GPU (2.4 GB for six windows here) until it is closed. RAM_GB changes nothing here.
RAM_GB = 25
pytomography.set_memory_budget(RAM_GB)

# %% The camera
def fwhm_keV(E):                                                        # the energy resolution: any function of E (keV)
    return -0.534 + 0.946 * np.sqrt(E + 0.006 * E ** 2)

def camera_with(hole_diameter_mm, septal_thickness_mm, hole_length_mm):
    return spectmc.Camera(
        spectmc.Collimator(hole_diameter_mm, septal_thickness_mm, hole_length_mm),   # lead, hexagonal holes
        crystal_mm=9.525,                                               # NaI(Tl) behind 1 mm of aluminium
        energy_resolution=fwhm_keV,
        intrinsic_fwhm_mm=3.8)                                          # at 140 keV

camera = camera_with(2.94, 1.14, 40.64)                                 # medium energy
print(f'FWHM {fwhm_keV(113.0):.1f} keV at 113 keV, {fwhm_keV(208.4):.1f} keV at 208 keV')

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
water = (density > 0.9) & (density < 1.1)                     # the phantom's water, without its walls and the bed
kBq_per_mL = 60 * water * (1 - sphere) + 600 * sphere
voxel_mL = (voxel_mm / 10) ** 3
decays = (kBq_per_mL * 1e3 * voxel_mL)[None]                  # [source, x, y, z]: decays in each voxel in one second
MBq = decays.sum() / 1e6
print(f'{MBq:.0f} MBq of Lu-177 in the phantom')

# %% The simulator
windows = [(w.lower, w.upper) for w in proj_meta.energy_windows]      # keV
angles_deg = np.arange(0.0, 360.0, 3.75)                               # 96 views
radii_mm = np.full(angles_deg.size, 260.0)                            # the axis to the collimator's face
simulator = spectmc.Simulator(camera, sources=['Lu-177'], windows=windows, angles_deg=angles_deg,
                              radii_mm=radii_mm, density=density, voxel_mm=voxel_mm)
print(simulator)
order = [4, 3, 5, 1, 0, 2]          # the windows from low to high energy: 113 keV's lower, peak, upper; then 208 keV's

# %% 1. The energy spectrum
views = [0, 24, 48, 72]
start = time.perf_counter()
spectrum = simulator.spectrum(decays, histories_per_view=5e7, views=views, components=True)
print(f'{len(views) * 5e7:.0e} photons in {time.perf_counter() - start:.1f} s; photons are followed down to {spectrum.from_keV:.0f} keV')
for w in [3, 0]:
    print(f'{windows[w][0]:.1f}-{windows[w][1]:.1f} keV: {spectrum.in_window(windows[w]) / MBq:.2f} counts per second per MBq, '
          f'{spectrum.in_window(windows[w], "scattered") / spectrum.in_window(windows[w]):.0%} scattered in the patient')

# %% Other isotopes
simulator.close()
low_energy, high_energy = camera_with(1.11, 0.16, 24.05), camera_with(4.0, 2.0, 59.7)

# %% 2. Projections, photon by photon
simulator = spectmc.Simulator(camera, sources=['Lu-177'], windows=windows, angles_deg=angles_deg,
                              radii_mm=radii_mm, density=density, voxel_mm=voxel_mm)
start = time.perf_counter()
parts = simulator.project(decays, histories_per_view=3e9, views=[0], arf=False, components=True)
seconds_photons = time.perf_counter() - start
print(f'{3e9:.0e} photons, one view, in {seconds_photons:.0f} s')
print(f"{'window (keV)':>14s} {'cps/MBq':>8s}  " + '  '.join(f'{p:>18s}' for p in parts.camera_parts) + '  scattered in the patient')

# %% 3. The ARF, and a whole acquisition
arf = simulator.build_arf()
print('built in %.0f s' % arf['seconds'] if arf['seconds'] else 'read from the cache', f"({arf['bytes'] / 1e9:.1f} GB on the GPU)")

start = time.perf_counter()
seconds_arf = time.perf_counter() - start
print(f'{3e9:.0e} photons, one view: {seconds_arf:.1f} s from the ARF, {seconds_photons:.0f} s photon by photon')

seconds_per_view = 15
start = time.perf_counter()
rate, rate_scattered = simulator.project(decays, histories_per_view=1e8, return_scatter=True)   # [window, view, r, z]
print(f'{1e8 * angles_deg.size:.1e} photons simulated in {time.perf_counter() - start:.0f} s')
expected, scattered = rate * seconds_per_view, rate_scattered * seconds_per_view
counts = np.random.default_rng(0).poisson(expected)                    # one noisy acquisition
for w in order:
    print(f'{windows[w][0]:6.1f}-{windows[w][1]:6.1f} keV: {counts[w].sum():>10,} counts, '
          f'{scattered[w].sum() / expected[w].sum():5.1%} scattered in the patient')
simulator.close()                                                   # frees its ARF on the GPU

# %% Ac-225: one chain, two sources
ac_windows = [(196.2, 239.8), (396.0, 484.0)]
ac = spectmc.Simulator(high_energy, sources=['Ac-225 + daughters before Bi-213', 'Bi-213 + daughters'],
                       windows=ac_windows, angles_deg=angles_deg, radii_mm=radii_mm, density=density, voxel_mm=voxel_mm)
ac_spectrum = ac.spectrum(np.concatenate([decays, 1.0034 * decays]), histories_per_view=5e7, views=views)
ac.close()
kind = ac_spectrum.kinds.index('total')
for lo, hi in ac_windows:
    keep = (ac_spectrum.energy_keV >= lo) & (ac_spectrum.energy_keV < hi)
    in_window = ac_spectrum.counts[:, kind, keep].sum(axis=1)
    print(f'{lo:.1f}-{hi:.1f} keV: ' + ', '.join(f'{n} {p / in_window.sum():.0%}' for n, p in zip(ac_spectrum.sources, in_window)))

# %% Save the simulation
folder = OUTPUT / 't_spectmc_simulation'
folder.mkdir(parents=True, exist_ok=True)
np.savez_compressed(folder / 'lu177_nema.npz', counts=counts, expected=expected, scattered=scattered,
                    windows_keV=np.array(windows), angles_deg=angles_deg, radii_mm=radii_mm, voxel_mm=voxel_mm,
                    seconds_per_view=seconds_per_view, spectrum_keV=spectrum.energy_keV, spectrum=spectrum.counts,
                    spectrum_kinds=np.array(spectrum.kinds), spectrum_components=spectrum.components,
                    camera_parts=np.array(spectrum.camera_parts), ac225_spectrum=ac_spectrum.counts,
                    ac225_sources=np.array(ac_spectrum.sources))
print(sorted(p.name for p in folder.iterdir()))
