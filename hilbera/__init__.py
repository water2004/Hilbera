"""Finite-dimensional quantum algebra, evolution, and measurement."""

from .algebra.linear import Bra, Ket, Operator, Scalar, SpaceError, dag, harmonic, time_coefficient
from .algebra.placement import on
from .algebra.spaces import Basis, HilbertSpace, Space, SumSpace, TensorSpace, identity, reorder, swap, zero
from .algebra.states import DensityOperator, density
from .backends import NATIVE, QUTIP
from .dynamics.backend import Backend, CompiledDynamics
from .dynamics.evolution import compile, evolution_map, evolve, evolve_once
from .dynamics.model import Dynamics, MHz, coherent, dissipator, ns
from .measurement.instrument import Instrument
from .measurement.operations import MeasurementOutcome, measure, measurement_outcomes
from .maps import OperatorMap, identity_map, instrument_map, kraus_map
from .numerics.coordinates import at_time, ket, matrix, operator, scalar_value
from .numerics.operator_space import OperatorSpace
from .numerics.states import density_diagnostics, expectation, trace
from .numerics.subsystems import partial_trace

__all__ = [
    "Backend", "Basis", "Bra", "CompiledDynamics", "DensityOperator", "Dynamics", "HilbertSpace",
    "Instrument", "Ket", "MHz", "MeasurementOutcome", "NATIVE", "Operator", "OperatorMap", "OperatorSpace",
    "QUTIP", "Scalar", "Space", "SpaceError", "SumSpace", "TensorSpace", "at_time", "coherent", "compile", "dag",
    "density", "density_diagnostics", "dissipator", "evolution_map", "evolve", "evolve_once", "expectation", "harmonic",
    "identity", "identity_map", "instrument_map", "ket", "kraus_map", "matrix", "measure", "measurement_outcomes",
    "ns", "on", "operator", "partial_trace", "reorder", "scalar_value", "swap", "time_coefficient", "trace", "zero",
]
