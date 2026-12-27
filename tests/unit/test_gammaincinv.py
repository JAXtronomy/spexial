"""Unit tests for `spexial.gammaincinv` and `spexial.gammainccinv`."""

from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import jax.scipy.special as jss
import mpmath as mp
import numpy as np
import pytest
from scipy.special import (
    gammainccinv as scipy_gammainccinv,
    gammaincinv as scipy_gammaincinv,
)

import spexial as sp


class _Pair(NamedTuple):
    """One of the two inverses with its references: the other tail's function too."""

    fn: Callable[..., Any]
    ref: Callable[..., Any]  # scipy's
    own: Callable[..., Any]  # the forward function it inverts
    other: Callable[..., Any]  # and its complement
    upper: bool  # whether it inverts Q


@pytest.fixture(
    params=[
        pytest.param(
            _Pair(
                sp.gammaincinv,
                scipy_gammaincinv,
                jss.gammainc,
                jss.gammaincc,
                upper=False,
            ),
            id="gammaincinv",
        ),
        pytest.param(
            _Pair(
                sp.gammainccinv,
                scipy_gammainccinv,
                jss.gammaincc,
                jss.gammainc,
                upper=True,
            ),
            id="gammainccinv",
        ),
    ]
)
def f(request: pytest.FixtureRequest) -> _Pair:
    """Each of the two functions in turn."""
    return request.param


A_GRID = [1e-3, 1e-2, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 100.0, 1e3, 1e4]
Y_GRID = [
    1e-300, 1e-100, 1e-30, 1e-10, 1e-5, 0.01, 0.1, 0.5, 0.9, 0.99,
    1 - 1e-5, 1 - 1e-10, 1 - 1e-15,
]  # fmt: skip


@pytest.fixture(autouse=True)
def _sixty_digits():
    """Reference values at 60 digits, without changing mpmath for other tests."""
    with mp.workdps(60):
        yield


def _true(a, y, upper):
    """The root of ``P(a, x) = y`` (``Q`` if ``upper``) at 60 digits.

    Solved on the smaller tail, whose probability ``1 - y`` is exact in mpmath,
    as a root of ``log tail(e^t) - log s``, which is well conditioned for every
    ``a`` and tail, started from the library's own answer.
    """
    a, y = mp.mpf(float(a)), mp.mpf(float(y))
    in_upper = (y <= 0.5) if upper else (y > 0.5)
    s = y if in_upper == upper else 1 - y
    if in_upper:
        g = lambda t: mp.log(
            mp.gammainc(a, mp.exp(t), mp.inf, regularized=True)
        ) - mp.log(s)
    else:
        g = lambda t: mp.log(mp.gammainc(a, 0, mp.exp(t), regularized=True)) - mp.log(s)
    t0 = mp.log(
        mp.mpf(
            float(
                sp.gammainccinv(float(a), float(y))
                if upper
                else sp.gammaincinv(float(a), float(y))
            )
        )
    )
    return mp.exp(mp.findroot(g, (t0 - 1e-6, t0 + 1e-6), solver="secant", tol=1e-50))


def _rel(got, true):
    return float(abs(mp.mpf(float(got)) / true - 1))


# ---------------------------------------------------------------------------
# Values


def test_matches_scipy_on_the_grid(f):
    """``a`` from 1e-3 to 1e4, ``y`` from 1e-300 to ``1 - 1e-15``, both tails.

    Points whose root is below the smallest normal number are skipped: this
    flushes them to ``0`` and scipy returns a denormal, which is tested below.
    At ``a < 0.5`` scipy is itself the less accurate of the two (see
    `test_small_a_against_mpmath`), so the tolerance there is scipy's.
    """
    a, y = np.meshgrid(A_GRID, Y_GRID)
    got, want = np.asarray(f.fn(a, y)), f.ref(a, y)
    keep = want > np.finfo(float).tiny
    rtol = np.where(a < 0.5, 5e-11, 5e-12)
    err = np.abs(got[keep] / want[keep] - 1)
    assert (err <= rtol[keep]).all(), err.max()


# The root is ``(p Gamma(a + 1))^(1/a)`` for small ``a`` and a lower-tail
# probability ``p``, so only for ``p`` not far below 1 is it a normal number
# at ``a = 1e-3``. Each function has its own list of points that qualify.
_SMALL_A = {
    "gammaincinv": [
        (1e-3, 0.5), (1e-3, 0.99), (1e-3, 1 - 1e-10), (1e-2, 0.01), (1e-2, 0.9),
        (0.1, 1e-30), (0.1, 1 - 1e-10), (0.5, 1e-100),
    ],
    "gammainccinv": [
        (1e-3, 0.5), (1e-3, 1e-10), (1e-3, 0.01), (1e-2, 0.99), (1e-2, 0.1),
        (0.1, 0.999), (0.1, 1e-10), (0.5, 0.999),
    ],
}  # fmt: skip


@pytest.mark.parametrize(
    ("name", "a", "y"), [(k, a, y) for k, v in _SMALL_A.items() for a, y in v]
)
def test_small_a_against_mpmath(name, a, y):
    """Small ``a``, where rounding of ``t = log x`` (up to 700 in size) is the limit.

    A relative error in ``x`` is an absolute error in ``log x``, which is a few
    ulps of a number of size ``|log x|``, and that is divided by ``a`` on the
    way: the bound grows like ``eps / a``, and is 1.3e-12 at ``a = 1e-3``.
    """
    upper = name == "gammainccinv"
    assert _rel(getattr(sp, name)(a, y), _true(a, y, upper)) < 5e-12


@pytest.mark.parametrize(
    ("a", "y"), [(2.0, 0.3), (7.5, 1e-12), (50.0, 0.9), (300.0, 1e-200), (1e4, 0.5)]
)
def test_against_mpmath(f, a, y):
    """Spot values at 60 digits, over the shapes where the start is least good."""
    assert _rel(f.fn(a, y), _true(a, y, f.upper)) < 1e-12


def test_round_trip(f):
    """The forward function of the result gives back the smaller tail.

    Compared as a relative error in the tail probability, so a lost tail shows.
    """
    a, y = np.meshgrid(
        [0.1, 0.5, 1.0, 3.0, 10.0, 100.0, 1e3, 1e4],
        [1e-300, 1e-100, 1e-30, 1e-10, 1e-5, 0.1, 0.5, 0.9, 1 - 1e-5, 1 - 1e-10],
    )
    x = f.fn(a, y)
    in_upper = (y <= 0.5) if f.upper else (y > 0.5)
    # Evaluate the tail we solved, not the other: 1 - y is exact for y >= 1/2.
    back = jnp.where(in_upper == f.upper, f.own(a, x), f.other(a, x))
    want = jnp.where(in_upper == f.upper, y, 1 - y)
    ok = np.asarray(x) > 1e-290
    np.testing.assert_allclose(np.asarray(back)[ok], np.asarray(want)[ok], rtol=1e-10)


def test_the_two_functions_are_the_same_root():
    """``gammaincinv(a, y) == gammainccinv(a, 1 - y)``, exactly where ``1 - y`` is."""
    a = jnp.asarray([0.3, 1.0, 4.0, 90.0])
    y = jnp.asarray([0.25, 0.5, 0.75, 0.125])  # 1 - y is exact
    np.testing.assert_allclose(
        sp.gammaincinv(a, y), sp.gammainccinv(a, 1 - y), rtol=2e-15
    )


def test_known_closed_forms():
    """``a = 1`` is the exponential distribution, ``a = 1/2`` a chi-square, 1 dof."""
    y = jnp.asarray([1e-10, 0.1, 0.5, 0.9])
    np.testing.assert_allclose(sp.gammaincinv(1.0, y), -jnp.log1p(-y), rtol=1e-14)
    np.testing.assert_allclose(sp.gammainccinv(1.0, y), -jnp.log(y), rtol=1e-14)
    # P(1/2, x) = erf(sqrt(x)), so x = erfinv(y)^2.
    np.testing.assert_allclose(sp.gammaincinv(0.5, y), jss.erfinv(y) ** 2, rtol=1e-13)


# ---------------------------------------------------------------------------
# Edges


_NAN, _INF = np.nan, np.inf
_EDGES = [
    (1.0, 0.0), (1.0, 1.0), (0.0, 0.5), (-1.0, 0.5), (1.0, -0.1), (1.0, 1.1),
    (_INF, 0.5), (1.0, _NAN), (_NAN, 0.5), (0.0, 0.0), (0.0, 1.0), (-1.0, 0.0),
    (-1.0, 1.0),
    (_INF, 0.0), (_INF, 1.0), (_NAN, 0.0), (_NAN, 1.0), (1.0, _INF), (1.0, -_INF),
    (-0.0, 0.0), (5e-324, 0.5),
]  # fmt: skip


@pytest.mark.parametrize(("a", "y"), _EDGES)
def test_edge_cases_match_scipy(f, a, y):
    """The endpoints are ``0`` and ``inf``, everything outside the domain is ``nan``.

    As scipy has it, including its odd corners: ``a = 0`` and ``a = inf`` give
    the endpoint values at ``y = 0, 1`` and ``nan`` between.
    """
    with np.errstate(all="ignore"):
        want = f.ref(a, y)
    np.testing.assert_array_equal(np.asarray(f.fn(a, y)), want)


def test_very_large_a_returns_promptly(f):
    """Past ``a = 1e7`` the library's series does not terminate: the start is used."""
    got = np.asarray(f.fn(jnp.asarray([1e8, 1e12, 1e300]), 0.5))
    np.testing.assert_allclose(got, [1e8, 1e12, 1e300], rtol=1e-8)


def test_a_root_below_the_smallest_normal_is_flushed(f):
    """At ``a = 1e-5`` the median is ``2^(-1/a)``, which no double holds: ``0``."""
    assert float(f.fn(1e-5, 0.5)) == 0.0


def test_nan_does_not_leak_into_other_lanes(f):
    """A `nan` lane, an out-of-domain lane and an endpoint do not touch the rest."""
    a = jnp.asarray([2.0, jnp.nan, 3.0, -1.0, 4.0])
    y = jnp.asarray([0.3, 0.3, jnp.nan, 0.3, 1.0])
    got = np.asarray(f.fn(a, y))
    assert np.isfinite(got[0])
    np.testing.assert_allclose(got[0], f.ref(2.0, 0.3), rtol=1e-12)
    assert np.isnan(got[[1, 2, 3]]).all()
    assert got[4] == (0.0 if f.upper else np.inf)


# ---------------------------------------------------------------------------
# Dtypes and shapes


def test_broadcasting(f):
    """``a`` and ``y`` broadcast against each other."""
    a = jnp.asarray([[1.0], [2.0], [3.0]])
    y = jnp.asarray([0.1, 0.5, 0.9, 0.99])
    got = f.fn(a, y)
    assert got.shape == (3, 4)
    np.testing.assert_allclose(got, f.ref(np.asarray(a), np.asarray(y)), rtol=1e-12)
    assert f.fn(2.0, 0.3).shape == ()


def test_integer_and_bool_input_gives_a_strong_float(f):
    """An integer ``a`` or ``y`` becomes the default float, not a truncation."""
    for a, y in [
        (2, 1),
        (jnp.asarray([1, 2]), 0),
        (jnp.asarray([True]), jnp.asarray([True])),
    ]:
        out = f.fn(a, y)
        assert out.dtype == jnp.result_type(float)
        assert not out.weak_type
        np.testing.assert_array_equal(
            np.asarray(out), f.ref(np.asarray(a), np.asarray(y))
        )


def test_integer_input_without_x64_is_a_strong_float32():
    """With x64 off, integer input gives float32."""
    jax.config.update("jax_enable_x64", False)  # noqa: FBT003
    try:
        for fn in (sp.gammaincinv, sp.gammainccinv):
            out = fn(jnp.asarray([2, 3]), 1)
            assert (out.dtype, out.weak_type) == (jnp.float32, False)
    finally:
        jax.config.update("jax_enable_x64", True)  # noqa: FBT003


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64"])
def test_dtype_is_kept_and_the_value_is_right_to_it(f, dtype):
    """Half types are computed in float32 and rounded back; every width is kept."""
    a = jnp.asarray([1.5, 3.0, 8.0], dtype=dtype)
    y = jnp.asarray([0.2, 0.6, 0.95], dtype=dtype)
    got = f.fn(a, y)
    assert got.dtype == jnp.dtype(dtype)
    want = f.ref(np.asarray(a, dtype=float), np.asarray(y, dtype=float))
    np.testing.assert_allclose(
        np.asarray(got, dtype=float),
        want,
        rtol={"bfloat16": 1e-2, "float16": 2e-3}.get(dtype, 3e-6),
    )


@pytest.mark.parametrize(
    "a",
    [
        jnp.asarray([1.0 + 1.0j]),
        jnp.asarray([1.0 + 0.0j], dtype="complex64"),
        1.0 + 1.0j,
    ],
)
def test_complex_input_is_rejected(f, a):
    """Real input only; complex raises `ValueError`, also while tracing."""
    with pytest.raises(ValueError, match="real a and y"):
        f.fn(a, 0.5)
    with pytest.raises(ValueError, match="real a and y"):
        jax.jit(f.fn)(a, 0.5)


@pytest.mark.parametrize(("a", "y"), [(0.5, 0.3), (3.0, 0.3), (40.0, 0.7), (2.0, 1e-8)])
def test_float32_against_scipy(f, a, y):
    """float32 is as accurate as the float32 `gammainc` it iterates on."""
    got = f.fn(jnp.float32(a), jnp.float32(y))
    assert got.dtype == jnp.float32
    want = f.ref(a, float(jnp.float32(y)))
    assert abs(float(got) / want - 1) < 5e-6


# ---------------------------------------------------------------------------
# jit, vmap and gradients


def test_jit_and_vmap_agree_with_the_direct_call(f):
    """The static iteration count lets it trace, and vmap is the elementwise call."""
    a = jnp.linspace(0.2, 30.0, 17)
    y = jnp.linspace(0.01, 0.99, 17)
    direct = f.fn(a, y)
    np.testing.assert_allclose(jax.jit(f.fn)(a, y), direct, rtol=1e-15)
    np.testing.assert_allclose(jax.vmap(f.fn)(a, y), direct, rtol=1e-15)
    np.testing.assert_allclose(
        jax.vmap(f.fn, in_axes=(0, None))(a, 0.4), f.fn(a, 0.4), rtol=1e-15
    )


def _density(a, x):
    """The gamma density ``x^(a-1) e^-x / Gamma(a)``, whose reciprocal is the slope."""
    return jnp.exp(jax.scipy.special.xlogy(a - 1, x) - x - jss.gammaln(a))


@pytest.mark.parametrize("a", [0.3, 1.0, 2.5, 40.0, 3000.0])
@pytest.mark.parametrize("y", [1e-200, 1e-8, 0.1, 0.5, 0.9, 1 - 1e-8])
def test_y_gradient_is_the_implicit_function_formula(f, a, y):
    """``dx/dy = +-1/f(x)``: ``+`` for ``P``, ``-`` for ``Q``.

    Checked against `jax.grad` of the function, and the formula is the one the
    rule is written from, so it is also checked against a central difference
    of the scipy function, which knows nothing about it.
    """
    got = float(jax.grad(f.fn, argnums=1)(a, y))
    x = float(f.fn(a, y))
    sign = -1.0 if f.upper else 1.0
    np.testing.assert_allclose(got, sign / float(_density(a, x)), rtol=1e-12)
    h = 1e-3 * min(
        y, 1 - y
    )  # not smaller: y +- h must be exact to a few digits at 1 - 1e-8
    fd = (f.ref(a, y + h) - f.ref(a, y - h)) / (2 * h)
    np.testing.assert_allclose(got, fd, rtol=1e-5 if a < 3000 else 1e-4)


@pytest.mark.parametrize(
    ("a", "y"), [(0.3, 0.2), (1.0, 0.5), (2.5, 0.9), (40.0, 0.01), (40.0, 0.99)]
)
def test_a_gradient_against_a_central_difference(f, a, y):
    """``dx/da = -P_a / f``, with ``P_a`` from `jax.scipy.special`."""
    got = float(jax.grad(f.fn, argnums=0)(a, y))
    h = 1e-5 * a
    fd = (f.ref(a + h, y) - f.ref(a - h, y)) / (2 * h)
    np.testing.assert_allclose(got, fd, rtol=2e-6)


def test_forward_mode_and_both_arguments_at_once(f):
    """`jvp` with both tangents is the sum of the two partial derivatives."""
    a, y, da, dy = 3.0, 0.4, 0.7, -0.2
    _, t = jax.jvp(f.fn, (a, y), (da, dy))
    ga, gy = jax.grad(f.fn, argnums=(0, 1))(a, y)
    np.testing.assert_allclose(t, ga * da + gy * dy, rtol=1e-13)


def test_second_derivative_in_y(f):
    """``x'' = -f'(x)/f(x)^3 * (+-1)^2``, with ``f'/f = (a - 1)/x - 1``."""
    a, y = 3.0, 0.4
    x = float(f.fn(a, y))
    density = float(_density(a, x))
    want = -((a - 1) / x - 1) / density**2
    got = float(jax.grad(jax.grad(f.fn, argnums=1), argnums=1)(a, y))
    np.testing.assert_allclose(got, want, rtol=1e-11)


def test_y_only_gradient_never_touches_the_a_rule(f):
    """With ``a`` constant the ``a``-derivative is not evaluated.

    At ``a = 1e-3`` and a tiny ``y`` the library's own ``a``-derivative is not
    something to depend on; the symbolic zero keeps it out.
    """
    g = jax.grad(lambda y: f.fn(1e-3, y))(1e-10)
    assert np.isfinite(float(g))


def test_gradient_under_jit_and_vmap(f):
    """`grad` of a `vmap` over both arguments, through `jit`."""
    a = jnp.linspace(0.5, 10.0, 9)
    y = jnp.linspace(0.05, 0.95, 9)
    ga, gy = jax.jit(jax.vmap(jax.grad(f.fn, argnums=(0, 1))))(a, y)
    ga0, gy0 = jax.vmap(jax.grad(f.fn, argnums=(0, 1)))(a, y)
    np.testing.assert_allclose(ga, ga0, rtol=1e-14)
    np.testing.assert_allclose(gy, gy0, rtol=1e-14)
    assert np.isfinite(np.asarray(ga)).all()
    assert np.isfinite(np.asarray(gy)).all()


def test_gradient_at_the_endpoints_is_not_nan(f):
    """``x'(y)`` at ``y = 0`` and ``1`` is a one-sided slope: ``0``, ``1``, ``inf``."""
    for y in (0.0, 1.0):
        for a in (0.5, 1.0, 2.0):
            assert not np.isnan(float(jax.grad(f.fn, argnums=1)(a, y)))
    # a = 1: x = -log(1 - y), so the slope at 0 is 1.
    assert abs(float(jax.grad(sp.gammaincinv, argnums=1)(1.0, 0.0))) == 1.0
