"""Native reachable-coordinate proofs exposed to external backend adapters."""
from .. import _core
from .density_coordinates import DensityCoordinates
from .support import projector_support, support as expression_support


def generator_relations(model):
    return _core.generator_relations(tuple(e._native for e in model._coherent_terms),
                                     tuple(e._native for e in model._collapse_terms))


def effective_coordinates(model, expression=None, silent=(), *, support=None):
    space = model.space
    if space is None:
        raise ValueError("effective-coordinate analysis needs the actual system space")
    if expression is not None:
        support = expression_support(expression)
        if expression.source.dim == 1 and expression.target == space and expression.source != space:
            support = projector_support(support, space.dim)
    return DensityCoordinates._wrap(_core.effective_density_coordinates(
        space._native, tuple(e._native for e in model._coherent_terms),
        tuple(e._native for e in model._collapse_terms), support, tuple(silent)))


def invariant_coordinates(model, coordinates, silent):
    return (not coordinates.restricted or
            effective_coordinates(model, silent=silent, support=coordinates.support).support == coordinates.support)


def amplitude_support(model, initial):
    if initial is None:
        return None
    return _core.model_amplitude_closure(generator_relations(model), model.space.dim, initial)


def amplitude_closure(dimension, initial, relations):
    return _core.amplitude_closure(dimension, initial, tuple(relations))


def hermitian_support(coordinates):
    return None if coordinates is None else _core.union_support(coordinates, _core.adjoint_support(coordinates))
