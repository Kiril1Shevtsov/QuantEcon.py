"""Post-process trajectories returned by backward IVP integration."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from quantecon import IVP


def polynomial_rhs(t, y, forcing):
    return np.array([2 * t + forcing, 0.5 - 3 * t**2])


def values(t, forcing):
    return np.array([t**2 + forcing * t + 1, 0.5 * t - t**3 + 2])


def backward_solution():
    forcing = -0.25
    model = IVP(polynomial_rhs)
    model.set_f_params(forcing)
    traj = model.solve(2, values(2, forcing), h=-0.125, T=0,
                       rtol=1e-12, atol=1e-13)
    assert_array_equal(traj[:, 0], np.linspace(2, 0, 17))
    traj.setflags(write=False)
    return model, traj, forcing


def test_interpolate_backward_trajectory_and_physical_time_derivatives():
    model, traj, forcing = backward_solution()
    query = np.array([0.6, 2., 1.75, 0., 1.2])
    expectations = (
        values(query, forcing),
        polynomial_rhs(query, None, forcing),
        np.array([np.full_like(query, 2), -6 * query]),
    )
    for order, expected in enumerate(expectations):
        result = model.interpolate(traj, query, der=order)
        assert_array_equal(result[:, 0], query)
        assert_allclose(result[:, 1:], expected.T, rtol=0, atol=2e-11)
        assert_array_equal(result, model.interpolate(traj[::-1], query, der=order))


def test_compute_residual_backward_trajectory():
    model, traj, _ = backward_solution()
    query = np.array([2., 0.375, 0., 1.125, 1.875])
    assert_allclose(model.compute_residual(traj, query), np.zeros((5, 3)),
                    rtol=0, atol=1e-12)


def test_backward_interpolation_exterior_behavior():
    model, traj, forcing = backward_solution()
    query = np.array([-0.125, 2.125])
    with pytest.raises(ValueError, match="not in the domain"):
        model.interpolate(traj, query)
    assert_allclose(model.interpolate(traj, query, ext=0)[:, 1:],
                    values(query, forcing).T, rtol=0, atol=2e-11)
    assert_array_equal(model.interpolate(traj, query, ext=1)[:, 1:],
                       np.zeros((2, 2)))


@pytest.mark.parametrize("times", [[2., 1., 1., 0.], [2., 0.5, 1.5, 0.]])
def test_backward_interpolation_still_rejects_invalid_knots(times):
    model = IVP(polynomial_rhs)
    traj = np.column_stack((times, np.arange(4.)))
    with pytest.raises(ValueError):
        model.interpolate(traj, np.array([1.]))
