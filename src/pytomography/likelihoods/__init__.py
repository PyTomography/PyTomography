"""Likelihoods: how well an object explains the measured data, which reconstruction algorithms maximise.

* :class:`PoissonLogLikelihood`: emission data (SPECT, PET), with an additive term for scatter and randoms; the one
  to use with a Monte Carlo system matrix too;
* :class:`NegativeMSELikelihood` and :class:`SARTWeightedNegativeMSELikelihood`: least squares (CT, SART), weighted
  by :func:`poisson_weights` for counts;
* :class:`Likelihood`: the base class.
"""
from .mse_objective import NegativeMSELikelihood, SARTWeightedNegativeMSELikelihood, poisson_weights
from .poisson_log_likelihood import PoissonLogLikelihood
from .likelihood import Likelihood