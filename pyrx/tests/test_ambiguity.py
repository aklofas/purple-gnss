import itertools

import numpy as np
import pytest

from pyrx.ambiguity import decorrelate, lambda_fix


def _problem(rng, n=6, rho=0.95):
    # strongly correlated float ambiguities, like a few epochs of L1 double differences
    base = np.ones((n, n)) * rho + np.eye(n) * (1 - rho)
    Q = 0.0025 * base  # sigma 0.05 cycles per ambiguity, 0.12 along the common mode
    truth = rng.integers(-50, 50, n)
    a = truth + rng.multivariate_normal(np.zeros(n), Q)
    return a, Q, truth


def test_decorrelate_is_unimodular_and_reconstructs_q():
    rng = np.random.default_rng(1)
    _, Q, _ = _problem(rng)
    Z, L, D = decorrelate(Q)
    assert abs(round(np.linalg.det(Z))) == 1 and Z.dtype.kind == "i"
    Qz = Z @ Q @ Z.T
    np.testing.assert_allclose(L.T @ np.diag(D) @ L, Qz, atol=1e-10, rtol=0)
    c = Qz / np.sqrt(np.outer(np.diag(Qz), np.diag(Qz)))
    # decorrelated: correlations at or below one half, the bound of the integer reduction
    assert np.abs(c - np.eye(len(c))).max() <= 0.5 + 1e-9
    assert np.abs(Q / 0.0025 - np.eye(len(c))).max() > 0.9


def test_lambda_fix_recovers_integers():
    rng = np.random.default_rng(2)
    for _ in range(20):
        a, Q, truth = _problem(rng)
        cands, norms = lambda_fix(a, Q, 2)
        assert cands.shape == (2, 6) and norms[0] <= norms[1]
        np.testing.assert_array_equal(cands[0], truth)


def test_lambda_ratio_orders_candidates():
    rng = np.random.default_rng(3)
    a, Q, _ = _problem(rng)
    cands, norms = lambda_fix(a, Q, 2)
    assert norms[1] / norms[0] > 3.0  # a clear case passes the ratio test
    # an ambiguous float vector (half-integer, uncorrelated) has two equally good candidates
    cands, norms = lambda_fix(np.array([0.5, 1.5]), np.eye(2) * 0.01, 2)
    assert norms[0] == pytest.approx(norms[1], rel=1e-9)  # ratio 1: must not pass a 3.0 test
    assert np.abs(cands - np.array([0.5, 1.5])).max() == 0.5
    assert not np.array_equal(cands[0], cands[1])


PAIR = np.array([[1.0, 0.9], [0.9, 1.0]])  # two ambiguities, correlated 0.9


@pytest.mark.parametrize(
    ("a", "first", "second"),
    [
        # by the quadratic form written out, with the inverse (1, -0.9; -0.9, 1) / 0.19
        ((0.49, -0.40), 0.0529 / 0.19, 0.0709 / 0.19),
        ((0.61, -0.28), 0.03394 / 0.19, 0.09994 / 0.19),  # a ratio of 2.94
        ((0.62, -0.27), 0.03262 / 0.19, 0.10262 / 0.19),  # and of 3.15
    ],
)
def test_lambda_fix_gives_the_two_best_with_their_costs(a, first, second):
    # the best is (1, 0) and the runner-up (0, -1); any other integer pair is 0.89 or
    # more from the float along the difference, which alone costs 0.89^2 / 0.2
    cands, norms = lambda_fix(np.array(a), PAIR, 2)
    np.testing.assert_array_equal(cands, [[1, 0], [0, -1]])
    np.testing.assert_allclose(norms, [first, second], rtol=1e-9)
    assert (norms[1] / norms[0] >= 3.0) == (a[0] >= 0.62)  # either side of the ratio test


def _enumerated(a, Q, m, reach=3):
    """The `m` integer vectors within `reach` of the rounded float with the smallest
    squared norms, and those norms: every candidate of the box tried."""
    Qi = np.linalg.inv(Q)
    near = np.rint(a).astype(int)
    costed = []
    for step in itertools.product(range(-reach, reach + 1), repeat=len(a)):
        z = near + np.array(step)
        costed.append((float((a - z) @ Qi @ (a - z)), tuple(z)))
    costed.sort()
    return np.array([z for _, z in costed[:m]]), np.array([c for c, _ in costed[:m]])


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_lambda_fix_is_the_exhaustive_search(n):
    # floats well off the integers under correlated covariances of every shape: the best
    # two (three in one dimension) and their costs against every candidate tried in turn
    rng = np.random.default_rng(20 + n)
    for _ in range(40):
        A = rng.normal(size=(n, n))
        Q = A @ A.T * rng.uniform(0.01, 1.0) + np.eye(n) * 1e-3
        a = rng.uniform(-20.0, 20.0, n)
        m = 3 if n == 1 else 2
        cands, norms = lambda_fix(a, Q, m)
        want, costs = _enumerated(a, Q, m, reach=6 if n < 4 else 3)
        if costs[m - 1] > 9.0 * np.linalg.eigvalsh(np.linalg.inv(Q))[0]:
            continue  # a candidate outside the box could cost as little: not a case
        np.testing.assert_allclose(norms, costs, rtol=1e-8, atol=1e-12)
        np.testing.assert_array_equal(cands, want)
        for z, cost in zip(cands, norms, strict=True):  # each cost is its own vector's
            assert (a - z) @ np.linalg.inv(Q) @ (a - z) == pytest.approx(cost, rel=1e-8)


def test_lambda_fix_on_one_ambiguity_and_on_an_integer():
    # one dimension: the two neighbors in order of distance, on either side of a half
    for a, want in ((2.3, [2, 3]), (-2.3, [-2, -3]), (2.7, [3, 2]), (-0.6, [-1, 0])):
        cands, norms = lambda_fix(np.array([a]), np.array([[0.04]]), 2)
        assert cands[:, 0].tolist() == want
        np.testing.assert_allclose(norms, [(a - z) ** 2 / 0.04 for z in want], rtol=1e-12)
    # a float that is an integer vector costs nothing; the runner-up is a step of both
    # along the correlation, (1, 1) or (-1, -1) at 0.2 / 0.19 (one alone costs 1 / 0.19)
    cands, norms = lambda_fix(np.array([3.0, -7.0]), PAIR, 2)
    np.testing.assert_array_equal(cands[0], [3, -7])
    assert norms[0] == 0.0 and norms[1] == pytest.approx(0.2 / 0.19, rel=1e-9)
    assert (cands[1] - cands[0]).tolist() in ([1, 1], [-1, -1])

