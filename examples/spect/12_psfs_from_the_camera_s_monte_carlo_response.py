"""PSFs from the camera's Monte Carlo response

The camera simulated once by spectmc, its angular response, the PSF at any distance, and what each camera parameter changes.

Script version of the tutorial at https://pytomography.readthedocs.io/en/latest/notebooks/t_arf_psf.html
It computes and saves the results; the plots, what only they need, and the explanations are in the notebook.
Generated from the notebook by docs/tools/export_scripts.py: edit the notebook, not this file.
"""
from pytomography import datasets

# The tutorial data: downloaded the first time it runs (see Tutorial data in the docs)
datasets.fetch("SPECT/Ac225-NEMA-SymT2")
DATA = datasets.data_dir()  # the PYTOMOGRAPHY_DATA folder, or ~/pytomography_data
# Results go here, never into the data folder
OUTPUT = datasets.output_dir("SPECT/Ac225-NEMA-SymT2")

import os
import time
import spectmc
from pytomography import io
from pytomography.transforms.SPECT import SPECTMonteCarloPSFTransform
from pytomography.utils.monte_carlo import monte_carlo_camera

# %% The camera
collimator = io.SPECT.collimator('SY-HE')            # the Siemens Symbia high energy collimator
detector = io.SPECT.detector('NaI-9.5mm')            # 3/8 inch NaI(Tl), its cover and backscatter
camera = io.SPECT.camera('Siemens Symbia T')          # energy resolution model and intrinsic resolution
# Or every value explicitly:
# collimator = dict(hole_diameter=4.0, septal_thickness=2.0, hole_length=59.7, hole_shape='hex', rotated=True,
#                   material='lead')                    # mm
# detector = dict(crystal_thickness=9.525, crystal_material='nai', cover_thickness=1.0, cover_material='aluminium',
#                 backscatter_thickness=100.0, backscatter_material='pmt')   # mm
print(collimator, detector, camera, sep='\n')
he = monte_carlo_camera(collimator, detector, camera)

# %% The angular response
file_NM = os.path.join(DATA, 'SPECT', 'Ac225-NEMA-SymT2', 'projection_data.IMA')
projections, object_meta, proj_meta = io.SPECT.read_dicom(file_NM)
index_peak, index_lower, index_upper = 3, 4, 5        # 396-484 keV, and the scatter windows below and above
windows = [(proj_meta.energy_windows[i].lower, proj_meta.energy_windows[i].upper)
           for i in (index_peak, index_lower, index_upper)]
start = time.time()
print(f'angular response in {time.time() - start:.0f} s (the table is read from the cache once built)')

# %% PSFs
photopeak = spectmc.psf_kernels(he, 'Ac-225 + daughters', windows[:1], lines=[440.44])[0]

# %% The photopeak line, or every line
every = spectmc.psf_kernels(he, 'Ac-225 + daughters', windows[:1])[0]
k_peak, k_every = photopeak([150.0], (1.0, 1.0), (161, 161))[0], every([150.0], (1.0, 1.0), (161, 161))[0]
print(f'at 150 mm, every line gives {k_every.sum() / k_peak.sum():.2f} times the photopeak line\'s counts')

# %% The transform
psf = SPECTMonteCarloPSFTransform('Ac-225 + daughters', proj_meta.energy_windows[index_peak], lines=[440.44],
                                  collimator=collimator, detector=detector, camera=camera)
print(type(psf).__name__, '| source:', psf.source, '| lines:', psf.lines, '| normalize:', psf.normalize)
