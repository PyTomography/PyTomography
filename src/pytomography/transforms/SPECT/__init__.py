"""The transforms of :class:`~pytomography.projectors.SPECT.SPECTSystemMatrix`.

Object-to-object (applied to the object rotated for each view):

* :class:`SPECTAttenuationTransform`: attenuation towards the detector, from a map in 1/mm;
* :class:`SPECTPSFTransform`: the distance-dependent collimator-detector response, Gaussian (or triangular for square
  holes);
* :class:`SPECTKernelPSFTransform`: the same response from arbitrary 2D kernels, one per distance;
* :class:`SPECTMonteCarloPSFTransform`: those kernels simulated by spectmc, the camera's response to a point of a source
  in air (septal penetration and collimator scatter included).

Projection-to-projection:

* :class:`CutOffTransform`: zero outside a mask of the detector's field of view;
* :class:`AdditiveTermTransform`: adds a term to the projections.
"""
from .attenuation import SPECTAttenuationTransform
from .psf import SPECTPSFTransform
from .psf_kernels import SPECTKernelPSFTransform, SPECTMonteCarloPSFTransform
from .cutoff import CutOffTransform
from .additive_term import AdditiveTermTransform