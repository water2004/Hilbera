"""Exact compact families of finite physical configurations.

A canonical zero-suppressed decision DAG has explicit decomposable product
nodes. Decisions extract every common Cartesian factor from their cofactors;
products store those independent factors directly. This preserves independent
alternatives even for an unfavourable primitive declaration order. ZERO is the
empty family and ONE contains only the empty configuration.

No global physical-space registry is used. Bounded caches share immutable DAG
nodes and may be discarded freely. Hashes accelerate structural equality; they
are never used as the sole equality test. Irreducible families can still need
exponentially many nodes, as can intermediate set operations.
"""

from functools import lru_cache
from math import prod

ZERO = 0
ONE = 1


class Node:
    __slots__ = ("_hash", "_support")

    def __setattr__(self, name, value):
        raise AttributeError("configuration nodes are immutable")

    def __hash__(self):
        return self._hash

    def __eq__(self, other):
        if self is other:
            return True
        if type(self) is not type(other) or self._hash != other._hash:
            return False
        pending, seen = [(self, other)], set()
        while pending:
            a, b = pending.pop()
            if a is b:
                continue
            if not isinstance(a, Node) or not isinstance(b, Node):
                if a != b:
                    return False
                continue
            pair = id(a), id(b)
            if pair in seen:
                continue
            seen.add(pair)
            if type(a) is not type(b) or a._hash != b._hash:
                return False
            if isinstance(a, Decision) and a.variable != b.variable:
                return False
            aa, bb = children(a), children(b)
            if len(aa) != len(bb):
                return False
            pending.extend(zip(aa, bb))
        return True


class Decision(Node):
    __slots__ = ("variable", "low", "high")

    def __init__(self, variable, low, high):
        object.__setattr__(self, "variable", variable)
        object.__setattr__(self, "low", low)
        object.__setattr__(self, "high", high)
        object.__setattr__(self, "_hash", hash((0, variable, low, high)))
        object.__setattr__(self, "_support", frozenset((variable,)) | support(low) | support(high))

    def __reduce__(self):
        return node, (self.variable, self.low, self.high)


class Product(Node):
    __slots__ = ("parts",)

    def __init__(self, parts):
        object.__setattr__(self, "parts", parts)
        object.__setattr__(self, "_hash", hash((1, parts)))
        object.__setattr__(self, "_support", frozenset().union(*(support(part) for part in parts)))

    def __reduce__(self):
        return _multiply, (self.parts,)


def support(root):
    return root._support if isinstance(root, Node) else frozenset()


def children(root):
    return root.parts if isinstance(root, Product) else (root.low, root.high)


@lru_cache(maxsize=32768)
def _decision(variable, low, high):
    return Decision(variable, low, high)


@lru_cache(maxsize=16384)
def _product_node(parts):
    return Product(parts)


def factor_roots(root):
    """Unique maximal independent Cartesian factors of a nonempty family."""
    if root == ZERO:
        raise ValueError("the empty configuration family has no Hilbert factorization")
    return () if root == ONE else root.parts if isinstance(root, Product) else (root,)


def _multiply(roots):
    parts = tuple(part for root in roots for part in factor_roots(root))
    if not parts:
        return ONE
    if len(parts) == 1:
        return parts[0]
    return _product_node(tuple(sorted(parts, key=lambda part: min(support(part)))))


@lru_cache(maxsize=16384)
def node(variable, low, high):
    """Canonical decision plus maximal common independent-factor extraction.

    Every Cartesian factor not containing the branching variable must occur
    in both cofactors. Their already maximal decompositions therefore give all
    common factors directly; the remaining decision is irreducible. A mandatory
    variable is itself an independent singleton-configuration factor.
    """
    if high == ZERO:
        return low
    if low == ZERO:
        return _multiply((_decision(variable, ZERO, ONE), high))
    low_factors, high_factors = factor_roots(low), factor_roots(high)
    common = set(low_factors).intersection(high_factors)
    low_rest = _multiply(part for part in low_factors if part not in common)
    high_rest = _multiply(part for part in high_factors if part not in common)
    residual = _decision(variable, low_rest, high_rest)
    return _multiply((*common, residual))


def atom(variable):
    return _decision(variable, ZERO, ONE)


def _top(root):
    return min(support(root)) if isinstance(root, Product) else root.variable if isinstance(root, Decision) else None


def _split(root, variable):
    if _top(root) != variable:
        return root, ZERO
    if isinstance(root, Decision):
        return root.low, root.high
    selected = next(part for part in root.parts if variable in support(part))
    rest = _multiply(part for part in root.parts if part is not selected)
    low, high = _split(selected, variable)
    return product(low, rest), product(high, rest)


def _common_factors(left, right):
    common = set(factor_roots(left)).intersection(factor_roots(right))
    if not common:
        return None
    return (_multiply(common),
            _multiply(part for part in factor_roots(left) if part not in common),
            _multiply(part for part in factor_roots(right) if part not in common))


@lru_cache(maxsize=16384)
def union(left, right):
    if left == ZERO or left == right:
        return right
    if right == ZERO:
        return left
    common = _common_factors(left, right)
    if common is not None:
        shared, a, b = common
        return product(shared, union(a, b))
    variable = min(v for v in (_top(left), _top(right)) if v is not None)
    a, b = _split(left, variable)
    c, d = _split(right, variable)
    return node(variable, union(a, c), union(b, d))


@lru_cache(maxsize=16384)
def intersection(left, right):
    if left == ZERO or right == ZERO:
        return ZERO
    if left == right:
        return left
    common = _common_factors(left, right)
    if common is not None:
        shared, a, b = common
        return product(shared, intersection(a, b))
    variable = min(v for v in (_top(left), _top(right)) if v is not None)
    a, b = _split(left, variable)
    c, d = _split(right, variable)
    return node(variable, intersection(a, c), intersection(b, d))


@lru_cache(maxsize=16384)
def difference(left, right):
    if left == ZERO or left == right:
        return ZERO
    if right == ZERO:
        return left
    common = _common_factors(left, right)
    if common is not None:
        shared, a, b = common
        return product(shared, difference(a, b))
    variable = min(v for v in (_top(left), _top(right)) if v is not None)
    a, b = _split(left, variable)
    c, d = _split(right, variable)
    return node(variable, difference(a, c), difference(b, d))


@lru_cache(maxsize=16384)
def product(left, right):
    """Cartesian union product on disjoint supports, retaining factorization."""
    if left == ZERO or right == ZERO:
        return ZERO
    if left == ONE:
        return right
    if right == ONE:
        return left
    if support(left).intersection(support(right)):
        raise ValueError("configuration product requires independent physical supports")
    return _multiply((left, right))


@lru_cache(maxsize=8192)
def project(root, retained):
    """Existentially forget identities, merging equal projected configurations."""
    if not isinstance(root, Node):
        return root
    if isinstance(root, Product):
        return _multiply(project(part, retained) for part in root.parts)
    low, high = project(root.low, retained), project(root.high, retained)
    return node(root.variable, low, high) if root.variable in retained else union(low, high)


def contains(root, configuration):
    configuration = frozenset(configuration)
    if not configuration.issubset(support(root)):
        return False
    if isinstance(root, Product):
        return all(contains(part, configuration.intersection(support(part))) for part in root.parts)
    while isinstance(root, Decision):
        if root.variable in configuration:
            configuration = configuration - {root.variable}
            root = root.high
        else:
            root = root.low
        if isinstance(root, Product):
            return contains(root, configuration)
    return root == ONE and not configuration


@lru_cache(maxsize=4096)
def count(root):
    """Count configurations by DAG recurrence, without listing them."""
    if isinstance(root, Product):
        return prod(count(part) for part in root.parts)
    return root if not isinstance(root, Node) else count(root.low) + count(root.high)


def weighted_dimension(root, dimensions):
    memo = {ZERO: 0, ONE: 1}

    def visit(current):
        if current not in memo:
            memo[current] = (prod(visit(part) for part in current.parts) if isinstance(current, Product)
                             else visit(current.low) + dimensions[current.variable] * visit(current.high))
        return memo[current]

    return visit(root)


@lru_cache(maxsize=4096)
def structure_key(root):
    """Stable exact DAG serialization used only to break coordinate-order ties."""
    indices, records = {ZERO: 0, ONE: 1}, []

    def visit(current):
        if current not in indices:
            if isinstance(current, Product):
                record = (1, tuple(visit(part) for part in current.parts))
            else:
                record = (0, current.variable, visit(current.low), visit(current.high))
            indices[current] = len(records) + 2
            records.append(record)
        return indices[current]

    return visit(root), tuple(records)


def node_count(root):
    seen, pending = set(), [root]
    while pending:
        current = pending.pop()
        if isinstance(current, Node) and current not in seen:
            seen.add(current)
            pending.extend(children(current))
    return len(seen)
