
"""A microphysical model for aircraft contrail formation and evolution."""

# Expose key classes to the top-level of the package
from .core.simulation import ContrailSimulation
from .core.parameter_space import ModelledParameterSpace
from .core.constants import baseline_params
from .results import SimulationResults
from .core import microphysics as mp
from . import plotting as pl