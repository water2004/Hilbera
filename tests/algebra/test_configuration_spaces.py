"""Configuration spaces checked against explicit finite-set mathematics."""

from functools import reduce
from itertools import combinations
import pickle
import random

import pytest

import hilbera as hb
from hilbera.algebra import configurations as cfg
from hilbera.algebra.space_base import UNIT
from hilbera.algebra.spaces import (
    SumSpace, TensorSpace, atoms, common_contexts, context_spaces, coordinate_at,
    coordinate_index, difference_space, factors, family, from_family, identities,
    inclusion_indices, intersection_space, is_subspace, tensor_product, tensor_quotient,
)


def primitive(dim=1):
    return hb.HilbertSpace(*(hb.Ket() for _ in range(dim)))


def explicit_root(configurations):
    result = cfg.ZERO
    for configuration in configurations:
        term = cfg.ONE
        for identity in sorted(configuration):
            term = cfg.product(term, cfg.atom(identity))
        result = cfg.union(result, term)
    return result


def all_configurations(identities):
    return [frozenset(items) for size in range(len(identities) + 1)
            for items in combinations(identities, size)]


def test_decision_dag_matches_independent_finite_family_operations():
    identities = tuple(("reference", index) for index in range(5))
    universe = all_configurations(identities)
    rng = random.Random(19493)
    for _ in range(100):
        left = set(rng.sample(universe, rng.randrange(len(universe) + 1)))
        right = set(rng.sample(universe, rng.randrange(len(universe) + 1)))
        a, b = explicit_root(left), explicit_root(right)
        for root, expected in ((cfg.union(a, b), left | right),
                               (cfg.intersection(a, b), left & right),
                               (cfg.difference(a, b), left - right)):
            assert cfg.count(root) == len(expected)
            assert {item for item in universe if cfg.contains(root, item)} == expected
            assert root == explicit_root(reversed(sorted(expected, key=lambda item: tuple(sorted(item)))))
        retained = frozenset(rng.sample(identities, rng.randrange(len(identities) + 1)))
        projected = {item & retained for item in left}
        assert cfg.project(a, retained) == explicit_root(projected)
        dimensions = dict(zip(identities, (1, 2, 3, 2, 1), strict=True))
        reference_dim = sum(reduce(lambda x, y: x * y, (dimensions[i] for i in item), 1) for item in left)
        assert cfg.weighted_dimension(a, dimensions) == reference_dim



def test_exact_factor_recovery_agrees_with_expanded_cartesian_reference():
    variables = tuple(("factor-reference", i) for i in range(6))
    # Interleaved supports are deliberately unfavourable for an ordinary ZDD.
    first, second = all_configurations(variables[::2]), all_configurations(variables[1::2])
    rng = random.Random(7301)
    for _ in range(50):
        a = set(rng.sample(first, rng.randrange(1, len(first) + 1)))
        b = set(rng.sample(second, rng.randrange(1, len(second) + 1)))
        expanded = {x | y for x in a for y in b}
        factored = cfg.product(explicit_root(a), explicit_root(b))
        assert factored == explicit_root(expanded)
        assert cfg.count(factored) == len(expanded)


def test_hash_collision_cannot_replace_exact_configuration_equality():
    # These distinct persistent identities deliberately collide in the native
    # 64-bit digest. Read-only native nodes still compare their exact structure.
    first = cfg.atom(("collision-reference-a", 0))
    second = cfg.atom(("collision-reference-b", 18446674529599067390))
    assert hash(first) == hash(second)
    assert first != second
    assert cfg.count(cfg.union(first, second)) == 2
    assert cfg.intersection(first, second) == cfg.ZERO


def test_distributivity_is_one_identity_with_canonical_factored_coordinates():
    A, B, C, D = (primitive(n) for n in (2, 3, 2, 1))
    left, right = (A | B) & C, (C & B) | (C & A)
    assert left == right and hash(left) == hash(right) and left.dim == right.dim == 10
    assert type(left) is type(right) is TensorSpace
    assert factors(left) == factors(right) == (A | B, C)
    key = {left: "same physical basis"}
    assert key[right] == "same physical basis"
    all_four = (A | B) & (C | D)
    expanded = (A & C) | (B & D) | (A & D) | (B & C)
    assert all_four == expanded and hash(all_four) == hash(expanded)
    assert factors(all_four) == factors(expanded) == (A | B, C | D)
    assert [coordinate_at(left, i) for i in range(left.dim)] == [coordinate_at(right, i) for i in range(right.dim)]
    assert primitive(2) != A


def test_duplicate_configurations_and_concurrent_identities_are_strict():
    A, B, N = (primitive() for _ in range(3))
    for repeated in (lambda: A & A, lambda: (A | B) & A,
                     lambda: (A & N) | (A & N),
                     lambda: ((A | B) & N) | (A & N),
                     lambda: (UNIT | A) & (UNIT | A)):
        with pytest.raises(hb.SpaceError, match="repeat"):
            repeated()
    # The same nucleus in exclusive electronic configurations remains one
    # shared factor, including when distribution is written by the caller.
    assert (A & N) | (B & N) == (A | B) & N
    assert identities((A & N) | (B & N)) == identities(A) | identities(B) | identities(N)


def test_empty_configuration_is_a_real_unit_and_can_be_a_sector():
    A, B = primitive(2), primitive(1)
    assert UNIT & A == A & UNIT == A
    assert UNIT != B
    optional = UNIT | A
    assert optional.dim == 3
    assert is_subspace(UNIT, optional)
    assert coordinate_at(optional, 0) == ()
    assert coordinate_index(optional, ()) == 0
    assert tensor_quotient(optional & B, B) == optional
    with pytest.raises(hb.SpaceError, match="repeat"):
        optional | UNIT
    assert from_family(cfg.ONE, ()) is UNIT
    assert from_family(cfg.ZERO, ()) is None


def test_configuration_inclusion_and_tensor_factorization_are_distinct():
    A, B, N, F = (primitive(n) for n in (2, 3, 2, 1))
    space = ((A & N) | (B & N)) & F
    assert is_subspace(A & N & F, space)
    assert not is_subspace(N, space)
    assert tensor_quotient(space, N) == (A | B) & F
    assert tensor_quotient(space, A | B) == N & F
    assert tensor_quotient(A | (B & N), N) is None
    assert intersection_space((A | B) & N, A & N) == A & N
    assert difference_space((A | B) & N, A & N) == B & N
    assert difference_space(space, space) is None


def test_complete_local_contexts_include_all_spectators_without_compression():
    A, B, C, N, F = (primitive() for _ in range(5))
    local = A | B
    ambient = (local & N) | (local & F) | C
    assert common_contexts(local, ambient, identities(local)) == N | F
    complete, partial = context_spaces(local, (local & N) | (A & F), identities(local))
    assert complete == N and partial == F
    with pytest.raises(hb.SpaceError, match="part of a declared local endpoint"):
        common_contexts(local, (local & N) | (A & F), identities(local))
    assert common_contexts(A, A | B, identities(A)) is UNIT
    assert common_contexts(N, A | B, identities(N)) is None
    # Source/target union defines activity: A is not a spectator of A -> B.
    assert common_contexts(A, (A & N) | (B & N), identities(A | B)) == N
    # An endpoint containing UNIT needs that entire local vacuum sector too.
    assert context_spaces(UNIT | A, A & N, identities(A)) == (None, N)


def test_irregular_configuration_coordinate_roundtrip_and_inclusions():
    A, B, C = (primitive(n) for n in (2, 3, 2))
    space = UNIT | A | (A & C) | (B & C)
    # Different configurations remain mutually orthogonal even when some
    # primitive identities occur in more than one of them.
    labels = [coordinate_at(space, i) for i in range(space.dim)]
    assert len(set(labels)) == space.dim == 13
    assert [coordinate_index(space, label) for label in labels] == list(range(space.dim))
    selected = A | (B & C)
    rows = inclusion_indices(selected, space)
    assert len(set(rows)) == selected.dim
    assert [labels[i] for i in rows] == [coordinate_at(selected, i) for i in range(selected.dim)]
    with pytest.raises(hb.SpaceError):
        inclusion_indices(B, space)


def test_configuration_pickle_keeps_identity_dimension_hash_and_coordinates():
    A, B, C = (primitive(n) for n in (2, 3, 2))
    original = ((A | B) & C) | UNIT
    restored_a, restored_b, restored_c, restored = pickle.loads(pickle.dumps((A, B, C, original)))
    reconstructed = (restored_a & restored_c) | (restored_b & restored_c) | UNIT
    assert reconstructed == restored == original
    assert hash(reconstructed) == hash(restored) == hash(original)
    assert [coordinate_at(restored, i) for i in range(restored.dim)] == [coordinate_at(original, i) for i in range(original.dim)]
    assert atoms(restored) == (A, B, C)


@pytest.mark.parametrize("grouped", (False, True))
def test_many_independent_alternatives_remain_compact_for_both_identity_orders(grouped):
    n = 64
    if grouped:
        a, b = [primitive() for _ in range(n)], [primitive() for _ in range(n)]
    else:
        pairs = [(primitive(), primitive()) for _ in range(n)]
        a, b = map(list, zip(*pairs, strict=True))
    choices = [x | y for x, y in zip(a, b, strict=True)]
    space = tensor_product(*choices)
    reversed_space = tensor_product(*reversed(choices))
    assert space == reversed_space and hash(space) == hash(reversed_space)
    assert space.dim == cfg.count(family(space)) == 2**n
    assert cfg.node_count(family(space)) == 2 * n + 1
    assert len(factors(space)) == n
    assert tensor_quotient(space, choices[n//2]) == tensor_product(*(part for i, part in enumerate(choices) if i != n//2))
    assert common_contexts(choices[n//2], space, identities(choices[n//2])).dim == 2**(n - 1)
    rest = tensor_product(*(part for i, part in enumerate(choices) if i != n - 1))
    # Set operations must keep unaffected independent factors. Splitting every
    # spectator decision here would be exponential under the grouped order.
    branch = rest & a[-1]
    assert difference_space(space, branch) == rest & b[-1]
    assert intersection_space(space, branch) == branch
    # A different factorization is checked without expanding the other 62
    # factors, whose configuration count is already intractable to enumerate.
    pair = (a[0] & a[1]) | (a[0] & b[1]) | (b[0] & a[1]) | (b[0] & b[1])
    assert pair & tensor_product(*choices[2:]) == space
