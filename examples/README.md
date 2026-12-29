# PyTomography example scripts

Plain-Python versions of every tutorial: the code that computes and saves the results, without the plots,
what only the plots need, or the explanations, so you can read a whole pipeline at a glance or run it as a
script. Each file links to the full tutorial on the docs site.

These files are generated from the notebooks in `docs/source/notebooks` by `docs/tools/export_scripts.py`.
Edit the notebook, then run that script; CI checks the two match.

Each script downloads the data it reads with `pytomography.datasets.fetch()`; the Tutorial data page of the
docs lists every dataset.

## SPECT

| Script | What it does |
|---|---|
| [`spect/01_simind_introduction.py`](spect/01_simind_introduction.py) | A complete OSEM pipeline on Monte Carlo data, from projections to a reconstructed image. [Tutorial](https://pytomography.readthedocs.io/en/latest/notebooks/t_siminddata.html) |
| [`spect/02_dicom_introduction.py`](spect/02_dicom_introduction.py) | Reconstruct a phantom exported from a clinical scanner and compare with the vendor image. [Tutorial](https://pytomography.readthedocs.io/en/latest/notebooks/t_dicomdata.html) |
| [`spect/03_reconstruction_algorithms.py`](spect/03_reconstruction_algorithms.py) | OSEM, BSREM, OSMAPOSL and KEM side by side on the same data. [Tutorial](https://pytomography.readthedocs.io/en/latest/notebooks/t_algorithms.html) |
| [`spect/04_accuracy_against_known_truth.py`](spect/04_accuracy_against_known_truth.py) | Measure bias and noise in each sphere of a simulated phantom, with OSEM and BSREM. [Tutorial](https://pytomography.readthedocs.io/en/latest/notebooks/t_accuracy_known_truth.html) |
| [`spect/05_multiple_bed_positions.py`](spect/05_multiple_bed_positions.py) | Reconstruct several bed positions and stitch them into one volume. [Tutorial](https://pytomography.readthedocs.io/en/latest/notebooks/t_dicommultibed.html) |
| [`spect/06_multiple_photopeaks.py`](spect/06_multiple_photopeaks.py) | Joint reconstruction over two photopeaks of the same isotope. [Tutorial](https://pytomography.readthedocs.io/en/latest/notebooks/t_dualpeak.html) |
| [`spect/07_uncertainty_estimation.py`](spect/07_uncertainty_estimation.py) | Voxel and region uncertainty that comes out of the reconstruction itself. [Tutorial](https://pytomography.readthedocs.io/en/latest/notebooks/t_uncertainty_spect.html) |
| [`spect/08_monte_carlo_reconstruction_simulated_lu_177.py`](spect/08_monte_carlo_reconstruction_simulated_lu_177.py) | Hybrid and full Monte Carlo system matrices with one or both photopeak windows, against the known truth. [Tutorial](https://pytomography.readthedocs.io/en/latest/notebooks/t_spect_mc.html) |
| [`spect/09_monte_carlo_reconstruction_measured_lu_177.py`](spect/09_monte_carlo_reconstruction_measured_lu_177.py) | The same six Monte Carlo reconstructions of a measured NEMA phantom, compared at equal recovery. [Tutorial](https://pytomography.readthedocs.io/en/latest/notebooks/t_spect_mc2.html) |
| [`spect/10_monte_carlo_reconstruction_ac_225_one_image_or_two.py`](spect/10_monte_carlo_reconstruction_ac_225_one_image_or_two.py) | Ac-225 as one image, or as two from two windows, the chain up to Bi-213 and Bi-213 onward. [Tutorial](https://pytomography.readthedocs.io/en/latest/notebooks/t_spect_mc_ac225.html) |
| [`spect/11_ge_starguide.py`](spect/11_ge_starguide.py) | A 12-head CZT system with body-contour sweeps. [Tutorial](https://pytomography.readthedocs.io/en/latest/notebooks/t_starguide.html) |
| [`spect/12_psfs_from_the_camera_s_monte_carlo_response.py`](spect/12_psfs_from_the_camera_s_monte_carlo_response.py) | The camera simulated once by spectmc, its angular response, the PSF at any distance, and what each camera parameter changes. [Tutorial](https://pytomography.readthedocs.io/en/latest/notebooks/t_arf_psf.html) |
| [`spect/13_ac_225_psf_modelling_simind.py`](spect/13_ac_225_psf_modelling_simind.py) | Alpha-emitter imaging with PSFs simulated by spectmc, penetration and collimator scatter included. [Tutorial](https://pytomography.readthedocs.io/en/latest/notebooks/t_ac225_simind_recon.html) |
| [`spect/14_ac_225_psf_modelling_dicom.py`](spect/14_ac_225_psf_modelling_dicom.py) | The same Monte Carlo PSFs on a measured Symbia T2 scan with a non-circular orbit. [Tutorial](https://pytomography.readthedocs.io/en/latest/notebooks/t_ac225_dicom_recon.html) |
| [`spect/15_ac_225_dual_photopeak.py`](spect/15_ac_225_dual_photopeak.py) | One image from the 218 and 440 keV photopeaks (ARF PSFs at 440 keV), against each peak alone. [Tutorial](https://pytomography.readthedocs.io/en/latest/notebooks/t_ac225_dualpeak.html) |
| [`spect/16_cardiac_reorientation.py`](spect/16_cardiac_reorientation.py) | Reconstruct myocardial perfusion data and reorient it to the short axis. [Tutorial](https://pytomography.readthedocs.io/en/latest/notebooks/t_CardiacReorientation.html) |
| [`spect/17_reconstruction_algorithms_on_measured_data.py`](spect/17_reconstruction_algorithms_on_measured_data.py) | OSEM, OSMAPOSL, BSREM and KEM on a measured NEMA phantom, compared by sphere contrast, background noise and data fit at every iteration. [Tutorial](https://pytomography.readthedocs.io/en/latest/notebooks/t_algorithms_measured.html) |
| [`spect/18_filtered_back_projection_spect.py`](spect/18_filtered_back_projection_spect.py) | Filtered back projection of a Lu-177 NEMA phantom scan, with Chang's attenuation correction, next to OSEM. [Tutorial](https://pytomography.readthedocs.io/en/latest/notebooks/t_fbp_spect.html) |
| [`spect/19_cgls_on_a_patient.py`](spect/19_cgls_on_a_patient.py) | Conjugate gradients for least squares on a two-bed Lu-177 PSMA patient, beside OSEM: the exact transpose it needs, when to stop, a diagonal preconditioner, weighted least squares, and its negative values. [Tutorial](https://pytomography.readthedocs.io/en/latest/notebooks/t_cgls.html) |
| [`spect/20_kernel_em_with_a_pet_prior.py`](spect/20_kernel_em_with_a_pet_prior.py) | Lu-177 SPECT of the Zubal phantom reconstructed with kernels from a Ga-68 PET image: one from its intensities, one learned by a 3D U-Net, beside MLEM. [Tutorial](https://pytomography.readthedocs.io/en/latest/notebooks/t_kernel_deep_kernel_spect_recon.html) |
| [`spect/21_pinhole_spect_cubresa_spark.py`](spect/21_pinhole_spect_cubresa_spark.py) | A single-pinhole preclinical scan of three Tc-99m line sources, simulated in GATE, reconstructed with OSEM and checked against STIR's reconstruction of the same data. [Tutorial](https://pytomography.readthedocs.io/en/latest/notebooks/t_pinhole_spark.html) |
| [`spect/22_paired_low_count_bias_and_noise.py`](spect/22_paired_low_count_bias_and_noise.py) | Compare OSEM and conjugate-gradient reconstructions using paired Poisson draws, known source volumes, and independent ensemble noise. [Tutorial](https://pytomography.readthedocs.io/en/latest/notebooks/t_jaszczak_low_count.html) |

## PET

| Script | What it does |
|---|---|
| [`pet/01_pet_introduction_list_mode_and_sinograms.py`](pet/01_pet_introduction_list_mode_and_sinograms.py) | Reconstruct the same true coincidences as list mode and as sinograms, with normalisation and attenuation. [Tutorial](https://pytomography.readthedocs.io/en/latest/notebooks/t_pet_introduction.html) |
| [`pet/02_gate_sinogram.py`](pet/02_gate_sinogram.py) | Non-TOF sinogram reconstruction of a simulated brain phantom with scatter and randoms. [Tutorial](https://pytomography.readthedocs.io/en/latest/notebooks/t_PETGATE_scat_sino.html) |
| [`pet/03_gate_tof_sinogram.py`](pet/03_gate_tof_sinogram.py) | Time-of-flight sinogram reconstruction with TOF scatter estimation. [Tutorial](https://pytomography.readthedocs.io/en/latest/notebooks/t_PETGATE_scat_sinoTOF.html) |
| [`pet/04_gate_list_mode.py`](pet/04_gate_list_mode.py) | List-mode reconstruction with scatter and randoms correction. [Tutorial](https://pytomography.readthedocs.io/en/latest/notebooks/t_PETGATE_scat_lm.html) |
| [`pet/05_gate_tof_list_mode.py`](pet/05_gate_tof_list_mode.py) | Time-of-flight list-mode reconstruction with TOF scatter. [Tutorial](https://pytomography.readthedocs.io/en/latest/notebooks/t_PETGATE_scat_lmTOF.html) |
| [`pet/06_ge_discovery_mi.py`](pet/06_ge_discovery_mi.py) | Clinical list mode exported from GE Duetto, with time of flight. [Tutorial](https://pytomography.readthedocs.io/en/latest/notebooks/t_GE_HDF5.html) |
| [`pet/07_pet_uncertainty_estimation.py`](pet/07_pet_uncertainty_estimation.py) | Uncertainty estimates for a clinical PET reconstruction. [Tutorial](https://pytomography.readthedocs.io/en/latest/notebooks/t_uncertainty_pet.html) |
| [`pet/08_petsird_list_mode.py`](pet/08_petsird_list_mode.py) | A Siemens Biograph mMR scan in ETSI's open PETSIRD format, reconstructed without and with scatter correction. [Tutorial](https://pytomography.readthedocs.io/en/latest/notebooks/t_PETSIRD.html) |
| [`pet/09_deep_image_prior.py`](pet/09_deep_image_prior.py) | Build a PyTorch network and use it as the image model inside the reconstruction. [Tutorial](https://pytomography.readthedocs.io/en/latest/notebooks/t_PETGATE_DIP.html) |

## CT

| Script | What it does |
|---|---|
| [`ct/01_dicom_ct_pd.py`](ct/01_dicom_ct_pd.py) | Filtered back projection of raw projections from a 3rd-generation clinical CT scanner, then the settings that reproduce the scanner's own images. [Tutorial](https://pytomography.readthedocs.io/en/latest/notebooks/t_CT_GEN3.html) |
| [`ct/02_cone_beam_micro_ct.py`](ct/02_cone_beam_micro_ct.py) | FDK and OS-SART on a laboratory micro-CT scan of glass beads, with the centre of rotation found from the data. [Tutorial](https://pytomography.readthedocs.io/en/latest/notebooks/t_CT_microct.html) |
| [`ct/03_filtered_back_projection_ct_windows_and_memory.py`](ct/03_filtered_back_projection_ct_windows_and_memory.py) | Helical filtered back projection of a clinical chest CT with six windows, their noise against resolution, and the memory settings that fit a given machine. [Tutorial](https://pytomography.readthedocs.io/en/latest/notebooks/t_fbp_ct.html) |

## Proton CT

| Script | What it does |
|---|---|
| [`pct/01_single_sided_proton_ct_of_the_abdomen.py`](pct/01_single_sided_proton_ct_of_the_abdomen.py) | A simulated 330 MeV scan with a calorimeter behind the patient and nothing in front, reconstructed by two-pass filtered back projection and SART along curved paths, and scored on organs and range errors against the true stopping power. [Tutorial](https://pytomography.readthedocs.io/en/latest/notebooks/t_pct_abdomen.html) |

## Building with PyTomography

| Script | What it does |
|---|---|
| [`development/01_implementing_a_new_system_matrix.py`](development/01_implementing_a_new_system_matrix.py) | Write your own forward and back projector and reuse every algorithm in the library. [Tutorial](https://pytomography.readthedocs.io/en/latest/notebooks/t_examplesystemmatrix.html) |
| [`development/02_plotting_utilities.py`](development/02_plotting_utilities.py) | Fused SPECT/CT views and other figure helpers. [Tutorial](https://pytomography.readthedocs.io/en/latest/notebooks/t_plotting.html) |
