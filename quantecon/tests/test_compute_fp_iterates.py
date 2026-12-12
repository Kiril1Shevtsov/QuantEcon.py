"""Numerical checks for storage of default fixed-point iterates."""
from fractions import Fraction

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from quantecon import compute_fixed_point


# Independent dyadic Bellman model. The exact equations are
# 6x - 2y = 2 and -x + 5y = 6, giving (11/14, 19/14).
_TRANSITION = np.array([[0.5, 0.5], [0.25, 0.75]])
_REWARD = np.array([0.25, 0.75])
_TARGET = [float(Fraction(11, 14)), float(Fraction(19, 14))]


def _bellman(v):
    return _REWARD + 0.5 * (_TRANSITION @ v)


def _exact_residual(v):
    x, y = (Fraction(float(a)) for a in v)
    return max(abs((6*x - 2*y - 2) / 8), abs((-x + 5*y - 6) / 8))


@pytest.mark.parametrize("dtype", [np.bool_, np.int32, np.int64])
def test_fractional_iterates_from_integral_start(dtype):
    initial = np.zeros(2, dtype=dtype)
    first = compute_fixed_point(_bellman, initial, max_iter=1, verbose=0)
    assert_array_equal(first, [0.25, 0.75])
    assert first is not initial
    assert_array_equal(initial, [0, 0])

    limit = compute_fixed_point(_bellman, initial, error_tol=1e-10,
                                max_iter=100, verbose=0)
    assert_allclose(limit, _TARGET, rtol=0, atol=2e-10)
    assert _exact_residual(limit) <= Fraction(1, 10**10)
    assert_array_equal(initial, [0, 0])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_same_kind_float_iterates_still_mutate_in_place(dtype):
    initial = np.zeros(2, dtype=dtype)
    limit = compute_fixed_point(_bellman, initial, error_tol=1e-6,
                                max_iter=100, verbose=0)
    assert limit is initial
    assert limit.dtype == dtype
    assert_allclose(limit, _TARGET, rtol=0, atol=2e-6)


@pytest.mark.parametrize("dtype", [np.int8, np.int64])
def test_same_kind_integer_iterates_still_mutate_in_place(dtype):
    initial = np.array([2, 3], dtype=dtype)
    result = compute_fixed_point(
        lambda x: np.maximum(x.astype(np.int64)-1, 0), initial, verbose=0
    )
    assert result is initial
    assert_array_equal(result, [0, 0])


def test_complex_iterates_from_real_array_keep_imaginary_part():
    initial = np.zeros(1)
    target = 1.5 + 2j
    result = compute_fixed_point(lambda x: (x+target)/2, initial,
                                 error_tol=1e-10, verbose=0)
    assert_allclose(result, [target], rtol=0, atol=2e-10)
    assert_array_equal(initial, [0.0])
    assert result.dtype.kind == "c"


def test_promotion_can_follow_an_in_place_step():
    initial = np.array([0], dtype=np.int64)

    def transition(v):
        # A same-kind step increments the caller-owned array. Subsequent
        # fractional steps must not be assigned into that storage.
        if v[0] == 0:
            return v+1
        return (v+2.5) / 2

    result = compute_fixed_point(transition, initial, error_tol=1e-10,
                                 max_iter=100, verbose=0)
    assert_array_equal(initial, [1])
    assert_allclose(result, [2.5], rtol=0, atol=2e-10)
    assert result is not initial


def test_floating_iterate_storage_does_not_alias_operator_result():
    shared = np.array([0.25, 0.75])

    def operator(v):
        if v.dtype.kind == "i":
            return shared
        return _bellman(v)

    initial = np.zeros(2, dtype=np.int64)
    result = compute_fixed_point(operator, initial, error_tol=1e-10,
                                 max_iter=100, verbose=0)
    assert_array_equal(shared, [0.25, 0.75])
    assert_allclose(result, _TARGET, rtol=0, atol=2e-10)


def test_scalar_tuple_and_imitation_game_keep_distinct_behavior():
    scalar = compute_fixed_point(lambda z: (z+1.5)/2, 0, verbose=0,
                                 error_tol=1e-10)
    assert abs(scalar-1.5) <= 2e-10

    tuple_result = compute_fixed_point(_bellman, (0, 0), error_tol=1e-10,
                                       max_iter=100, verbose=0)
    assert_allclose(tuple_result, _TARGET, rtol=0, atol=2e-10)

    initial = np.zeros(2, dtype=np.int64)
    accelerated = compute_fixed_point(_bellman, initial, error_tol=1e-8,
                                      max_iter=90, verbose=0,
                                      method="imitation_game")
    assert _exact_residual(accelerated) <= Fraction(1, 10**8)
    assert_allclose(accelerated, _TARGET, rtol=0, atol=2e-8)
    assert_array_equal(initial, [0, 0])
