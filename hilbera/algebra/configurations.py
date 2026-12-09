"""Language views of the native exact configuration Decision/Product DAG.

Families and all set, factorization and counting algorithms are owned by the
native mathematical core. These adapters convert ordinary Python containers at
an explicit inspection/serialization boundary; they keep no second DAG or cache.
"""

from .. import _core

Node = _core.Configuration
Decision = _core.ConfigurationDecision
Product = _core.ConfigurationProduct
ZERO = _core.configuration_zero()
ONE = _core.configuration_one()
atom = _core.configuration_atom
node = _core.configuration_node
union = _core.configuration_union
intersection = _core.configuration_intersection
difference = _core.configuration_difference
product = _core.configuration_product
def contains(root, configuration):
    return _core.configuration_contains(root, tuple(configuration))


def _multiply(roots):
    return _core.configuration_multiply(tuple(roots))


def factor_roots(root):
    return tuple(_core.configuration_factors(root))


def support(root):
    return frozenset(root.support)


def children(root):
    return tuple(_core.configuration_children(root))


def project(root, retained):
    return _core.configuration_project(root, tuple(retained))


def count(root):
    return root.count


def weighted_dimension(root, dimensions):
    return _core.configuration_weighted_dimension(root, tuple(dimensions.items()))


def structure_key(root):
    return root.archive()


def node_count(root):
    return root.node_count()
