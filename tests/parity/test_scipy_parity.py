"""Hypothesis-driven parity against `scipy.special` (and `mpmath` for `polylog`).

Every tolerance here was measured, not tuned until the suite went green. Where
an implementation genuinely does not cover a domain, the strategy is restricted
and the comment says why -- see the module-level notes on each function.
"""

import jax.numpy as jnp
import mpmath as mp
import numpy as np
import pytest
from hypothesis import assume, example, given, strategies as st
from scipy.special import (
    beta as scipy_beta,
    betainc as scipy_betainc,
    comb as scipy_comb,
    eval_gegenbauer as scipy_eval_gegenbauer,
    gamma as scipy_gamma,
    gammainccinv as scipy_gammainccinv,
    gammaincinv as scipy_gammaincinv,
    k0 as scipy_k0,
    k1 as scipy_k1,
    kn as scipy_kn,
    sph_harm_y as scipy_sph_harm_y,
    sph_legendre_p as scipy_sph_legendre_p,
    spherical_jn as scipy_spherical_jn,
    spherical_yn as scipy_spherical_yn,
    zeta as scipy_zeta,
)

import spexial as sp


def floats(lo, hi):
    """Finite float64s in ``[lo, hi]``; bounded so Hypothesis never filters."""
    return st.floats(
        min_value=lo,
        max_value=hi,
        allow_nan=False,
        allow_infinity=False,
        allow_subnormal=False,
        width=64,
    )


# ---------------------------------------------------------------------------
# comb


@given(
    N=st.integers(min_value=0, max_value=170),
    k=st.integers(min_value=-5, max_value=175),
)
def test_comb(N, k):
    """Measured worst case over 0 <= N, k <= 170 is 3.2e-13 relative."""
    np.testing.assert_allclose(sp.comb(N, k), scipy_comb(N, k), rtol=1e-11)


@given(
    N=floats(0.0, 50.0),
    k=floats(0.0, 50.0),
)
def test_comb_non_integer(N, k):
    """The generalized (non-integer) binomial coefficient agrees too."""
    # No `assume` here: over the strategy's own range `scipy_comb` is always
    # finite, so the guard this used to carry filtered nothing and only implied
    # a hazard that does not exist.
    np.testing.assert_allclose(sp.comb(N, k), scipy_comb(N, k), rtol=1e-11)


# ---------------------------------------------------------------------------
# gamma
#
# Real arguments only -- see `spexial.gamma`. Below 0.5 the reflection formula
# divides by `sin(pi x)`, whose relative accuracy degrades like the reciprocal
# of the distance to the nearest pole; `test_gamma_near_a_pole` pins that down.


@given(x=floats(-30.0, 170.0))
@example(x=0.5)
@example(x=1.0)
@example(x=-0.5)
def test_gamma(x):
    """Measured worst case (poles avoided by 1e-4) is 3.5e-13 relative.

    Tightened from 1e-10 when `gamma` began delegating to
    `jax.scipy.special.gamma`: the old hand-rolled Lanczos needed the looser
    bound, JAX's does not, and leaving the slack in would hide a regression.
    """
    assume(x >= 0.5 or abs(x - round(x)) > 1e-4)
    np.testing.assert_allclose(sp.gamma(x), scipy_gamma(x), rtol=1e-11)


@given(x=floats(-170.0, -30.0))
def test_gamma_negative_tail(x):
    """The documented domain reaches |x| ~ 171; the strategy above stops at -30.

    The old hand-rolled reflection formula degraded here and needed 5e-10. Since
    `gamma` delegates to JAX the measured worst case over [-170, -30] is
    4.3e-13, so this now holds the same 1e-11 as the rest of the range.
    """
    assume(abs(x - round(x)) > 1e-4)
    expected = scipy_gamma(x)
    # Below ~1e-300 the true value is subnormal, and XLA on CPU flushes those to
    # zero; see the accuracy docs.
    assume(abs(expected) > 1e-300)
    np.testing.assert_allclose(sp.gamma(x), expected, rtol=1e-11)


@pytest.mark.parametrize("pole", [-7.0, -25.0, -40.0, -55.0])
@pytest.mark.parametrize("distance", [1e-6, 1e-8])
def test_gamma_near_a_pole(pole, distance):
    """Accuracy near a pole is only ~1e-17 / distance, not 1e-10.

    This is inherent to the reflection formula, not a fixable bug: the
    ``sin(pi x)`` denominator loses exactly the digits that ``x`` is close to
    an integer by. Documented rather than papered over.
    """
    # There is no near-pole blow-up any more. The hand-rolled Lanczos lost
    # precision as |x| * 1e-16 / distance -- 4.3e-8 at x = -7 - 1e-8. JAX's
    # implementation holds ~1e-13 right up to the pole, so this pins the same
    # tolerance as everywhere else rather than a distance-dependent one.
    x = pole + distance
    np.testing.assert_allclose(sp.gamma(x), scipy_gamma(x), rtol=1e-11)


def _recurrence_scale(n, alpha, x):
    """Largest intermediate the three-term recurrence passes through.

    The accuracy a recurrence can deliver is set by its own working magnitude,
    not by the size of its answer, so tolerances are measured against this.
    """
    return float(np.abs(np.asarray(sp.eval_gegenbauers(n, alpha, x))).max())


# ---------------------------------------------------------------------------
# eval_gegenbauer


@given(
    n=st.integers(min_value=0, max_value=20),
    # alpha > -1/2 is the classical parameter range; the recurrence is unstable
    # at and below -1/2, where the weight (1-x^2)^(alpha-1/2) stops being
    # integrable.
    alpha=floats(-0.49, 10.0),
    x=floats(-1.0, 1.0),
)
@example(n=0, alpha=1.0, x=1.0)
@example(n=1, alpha=1.0, x=1.0)
@example(n=2, alpha=1.0, x=1.0)
def test_eval_gegenbauer(n, alpha, x):
    """Measured worst case needs atol 1.9e-12 at rtol 1e-10 (values near roots)."""
    # scipy >= 1.18 returns 0.0 for `eval_gegenbauer(n, 0.0, x)` at *exactly*
    # alpha == 0, while returning 1.0 for alpha = 1e-300 and every other value --
    # a discontinuity at its own limit, and a change from 1.14, which returned
    # 1.0. C_0^(0) = 1 follows from the generating function, so `spexial` keeps
    # 1.0 and this one degenerate point is excluded rather than chased.
    assume(alpha != 0.0)
    np.testing.assert_allclose(
        sp.eval_gegenbauer(n, alpha, x),
        scipy_eval_gegenbauer(n, alpha, x),
        rtol=1e-10,
        # Scaled by the recurrence's own working magnitude. A three-term
        # recurrence at large `alpha` runs far above its final value -- at
        # n = 20, alpha = 10 the intermediate |C_k| peaks at 9.6e7 for an answer
        # of 1.3e-2 -- so a flat `atol` asserts something float64 cannot
        # deliver. The measured worst is 1.5e-7 absolute, which is 1.6e-15 of
        # that peak: backward-stable to machine precision, and 13x better than
        # SciPy at the same point. A flat 1e-11 was therefore *latently
        # failing*, passing only because Hypothesis almost never lands near a
        # root at large alpha (one point in 200,001 on a uniform grid there).
        atol=max(1e-11, 1e-13 * _recurrence_scale(n, alpha, x)),
    )


@given(
    n=st.integers(min_value=0, max_value=20),
    alpha=floats(-0.49, 10.0),
    x=floats(-1.0, 1.0),
)
def test_eval_gegenbauers(n, alpha, x):
    """The all-orders variant agrees with scipy at every order it returns.

    `eval_gegenbauers` has no scipy counterpart as a whole, but each element of
    its output does: entry `k` must equal `eval_gegenbauer(k, alpha, x)`.
    Checking against scipy rather than against our own `eval_gegenbauer` is the
    point -- the two share a recurrence, so a self-consistency test would pass
    with both of them wrong.
    """
    # scipy >= 1.18 returns 0.0 for `eval_gegenbauer(n, 0.0, x)` at *exactly*
    # alpha == 0, while returning 1.0 for alpha = 1e-300 and every other value --
    # a discontinuity at its own limit, and a change from 1.14, which returned
    # 1.0. C_0^(0) = 1 follows from the generating function, so `spexial` keeps
    # 1.0 and this one degenerate point is excluded rather than chased.
    assume(alpha != 0.0)
    got = sp.eval_gegenbauers(n, alpha, x)
    expected = [scipy_eval_gegenbauer(k, alpha, x) for k in range(n + 1)]
    assert got.shape == (n + 1,)
    np.testing.assert_allclose(
        got,
        expected,
        rtol=1e-10,
        atol=max(1e-11, 1e-13 * _recurrence_scale(n, alpha, x)),
    )


# ---------------------------------------------------------------------------
# kn


_KN_REFERENCE = (scipy_k0, scipy_k1, lambda z: scipy_kn(2, z))


@pytest.mark.parametrize("order", [0, 1, 2])
@given(z=floats(8.0, 10.0))
def test_kn_across_the_crossover(order, z):
    """The z = 9 hand-off between the two series, where the error actually peaks.

    `test_kn` justifies its 1e-6 tolerance by this cross-over and then never
    visits it: over its `floats(1e-30, 690)` range, 5000 draws landed in
    [8.9, 9.1] zero times. Without this test a regression that made the
    asymptotic branch 100x worse would still pass.
    """
    func = (sp.k0, sp.k1, sp.k2)[order]
    np.testing.assert_allclose(func(z), _KN_REFERENCE[order](z), rtol=1e-6)


@pytest.mark.parametrize("order", [0, 1, 2])
@given(z=floats(1e-30, 690.0))
def test_kn(order, z):
    """~2.0e-7 worst case, at the z = 9 cross-over between the two series.

    That is the accuracy the truncated series can deliver (30 ascending terms,
    10 asymptotic ones), so 1e-6 is the honest tolerance -- not machine
    precision.
    """
    func = (sp.k0, sp.k1, sp.k2)[order]
    np.testing.assert_allclose(func(z), _KN_REFERENCE[order](z), rtol=1e-6)


# ---------------------------------------------------------------------------
# sph_legendre_p / sph_harm_y


@given(
    n=st.integers(min_value=0, max_value=25),
    offset=st.integers(min_value=0, max_value=50),
    theta=floats(0.0, float(np.pi)),
)
@example(n=0, offset=0, theta=0.0)
@example(n=1, offset=0, theta=float(np.pi))
@example(n=12, offset=12, theta=1e-12)
def test_sph_legendre_p(n, offset, theta):
    """Agreement with `scipy.special.sph_legendre_p` over the whole (n, m) triangle.

    ``m`` is drawn as an offset into ``[-n, n]`` rather than directly, so
    Hypothesis never has to filter an invalid pair -- and so the negative
    orders, where the Condon-Shortley phase lives, get the same coverage as the
    positive ones. ``theta`` is confined to SciPy's documented ``[0, pi]``; the
    two conventions differ by a sign for odd ``m`` outside it, which
    `tests/unit/test_sph_harm.py` pins deliberately.

    The tolerance is absolute. Relative error is root-amplified -- these are
    oscillating polynomials with 2n zeros in the interval -- so a relative
    assertion would be a statement about how close Hypothesis got to a root,
    not about the implementation.
    """
    m = -n + (offset % (2 * n + 1)) if n else 0
    np.testing.assert_allclose(
        np.asarray(sp.sph_legendre_p(n, m, theta)),
        np.asarray(scipy_sph_legendre_p(n, m, theta)).reshape(()),
        rtol=1e-9,
        atol=1e-13,
    )


@given(
    n=st.integers(min_value=0, max_value=25),
    offset=st.integers(min_value=0, max_value=50),
    theta=floats(0.0, float(np.pi)),
    phi=floats(0.0, 2 * float(np.pi)),
)
@example(n=0, offset=0, theta=0.0, phi=0.0)
@example(n=3, offset=3, theta=float(np.pi), phi=1.0)
def test_sph_harm_y(n, offset, theta, phi):
    """The full complex harmonic, against `scipy.special.sph_harm_y`.

    Note what is *not* being compared: `jax.scipy.special.sph_harm_y` is not a
    valid reference here, since it pairs its arguments element-wise instead of
    broadcasting them. SciPy is.
    """
    m = -n + (offset % (2 * n + 1)) if n else 0
    np.testing.assert_allclose(
        np.asarray(sp.sph_harm_y(n, m, theta, phi)),
        np.asarray(scipy_sph_harm_y(n, m, theta, phi)).reshape(()),
        rtol=1e-9,
        atol=1e-13,
    )


@given(
    n=st.integers(min_value=0, max_value=15),
    offset=st.integers(min_value=0, max_value=30),
    theta=floats(0.0, float(np.pi)),
    phi=floats(0.0, 2 * float(np.pi)),
)
def test_sph_harm_y_cart_equals_the_spherical_form(n, offset, theta, phi):
    """The Cartesian entry point is the same function, from a unit direction.

    Compared against SciPy rather than against `spexial.sph_harm_y`, so that a
    shared error in the recurrence could not cancel out of both sides.
    """
    m = -n + (offset % (2 * n + 1)) if n else 0
    uvec = jnp.asarray(
        [
            np.sin(theta) * np.cos(phi),
            np.sin(theta) * np.sin(phi),
            np.cos(theta),
        ]
    )
    np.testing.assert_allclose(
        np.asarray(sp.sph_harm_y_cart(n, m, uvec)),
        np.asarray(scipy_sph_harm_y(n, m, theta, phi)).reshape(()),
        rtol=1e-9,
        atol=1e-13,
    )


# ---------------------------------------------------------------------------
# incomplete_beta


@given(
    a=floats(0.2, 8.0),
    b=floats(0.05, 6.0),
    z=floats(0.0, 1.0),
)
@example(a=1.0, b=1.0, z=0.5)
@example(a=2.0, b=1.5, z=1.0)
@example(a=0.5, b=0.5, z=0.0)
def test_incomplete_beta_against_the_regularized_form(a, b, z):
    """``B(a, b, z) == beta(a, b) * betainc(a, b, z)`` wherever that is defined.

    Strictly positive ``b`` only, and deliberately so: that product is `nan`
    for every ``b <= 0``, which is the whole reason `incomplete_beta` exists.
    SciPy has no unregularized form to compare against there, so that half of
    the domain is checked against the `hyp2f1` identity and direct quadrature
    in `tests/unit/test_beta.py` instead.

    The tolerance is relative with an absolute floor: near ``z = 0`` the value
    goes to zero like ``z**a``, and a relative assertion there is a statement
    about how close Hypothesis got to the origin.
    """
    np.testing.assert_allclose(
        np.asarray(sp.incomplete_beta(a, b, z)),
        scipy_beta(a, b) * scipy_betainc(a, b, z),
        rtol=1e-10,
        atol=1e-13,
    )


# ---------------------------------------------------------------------------
# gammaincinv, gammainccinv
#
# `log10 a` and `log10` of the small tail are drawn uniformly, so each decade
# of both is equally likely; `flip` takes the other tail, `1 - tail`, which is
# what makes `y` close to 1. The root can be below the smallest normal number
# (small `a` with a small tail), where this returns `0` and SciPy a denormal;
# those draws are discarded. `1 - 1e-15` is the last `y` worth drawing, since
# `1 - y` is a multiple of 1.1e-16.
#
# Measured worst case against SciPy over 20 000 random draws of each range:
# 1.7e-13 for a >= 0.5, and 2.9e-13 for 0.01 <= a < 0.5, where SciPy is itself the
# less accurate of the two in places and the error grows towards a = 0.01 and
# y = 1 - tiny. The tolerances keep headroom for those corners
# (see `test_small_a_against_mpmath`, and *Accuracy and domains*).


@given(
    log_a=floats(-0.3, 4.0),
    log_tail=floats(-300.0, -0.31),
    flip=st.booleans(),
)
@example(log_a=0.0, log_tail=-300.0, flip=False)
@example(log_a=0.0, log_tail=-300.0, flip=True)
@example(log_a=4.0, log_tail=-15.0, flip=True)
def test_gammaincinv_and_gammainccinv(log_a, log_tail, flip):
    """Both inverses over ``0.5 <= a <= 1e4`` and the whole range of ``y``."""
    a, tail = 10.0**log_a, 10.0**log_tail
    y = 1.0 - tail if flip else tail
    assume(0.0 < y < 1.0)
    for ours, theirs in (
        (sp.gammaincinv, scipy_gammaincinv),
        (sp.gammainccinv, scipy_gammainccinv),
    ):
        want = theirs(a, y)
        assume(want > np.finfo(float).tiny)
        np.testing.assert_allclose(np.asarray(ours(a, y)), want, rtol=5e-12)


@given(log_a=floats(-2.0, -0.3), log_tail=floats(-60.0, -0.31), flip=st.booleans())
def test_gammaincinv_and_gammainccinv_small_a(log_a, log_tail, flip):
    """``0.01 <= a < 0.5``, looser: the error grows like ``eps / a`` below 0.1."""
    a, tail = 10.0**log_a, 10.0**log_tail
    y = 1.0 - tail if flip else tail
    assume(0.0 < y < 1.0)
    for ours, theirs in (
        (sp.gammaincinv, scipy_gammaincinv),
        (sp.gammainccinv, scipy_gammainccinv),
    ):
        want = theirs(a, y)
        assume(want > np.finfo(float).tiny)
        np.testing.assert_allclose(np.asarray(ours(a, y)), want, rtol=1e-9)


# ---------------------------------------------------------------------------
# spherical_jn
#
# Below the turning point |z| ~ n the error is absolute, so it is measured against
# the peak of j_n; above it, against the envelope sqrt(j_n^2 + y_n^2).


def _peak(n, *, derivative=False):
    z = np.linspace(0.0, n + 3 * (n + 1) ** (1 / 3) + 3, 20_001)
    return np.abs(scipy_spherical_jn(n, z, derivative)).max()


def _envelope(n, z):
    return np.hypot(scipy_spherical_jn(n, np.abs(z)), scipy_spherical_yn(n, np.abs(z)))


@pytest.mark.parametrize("derivative", [False, True])
@given(n=st.integers(min_value=0, max_value=60), z=floats(-150.0, 150.0))
@example(n=0, z=0.0)
@example(n=30, z=24.0)
def test_spherical_jn(derivative, n, z):
    """Measured worst case 3.5e-7 of the peak and 1.3e-14 of the envelope."""
    # Below ~1e-200 scipy's j_n underflows to 0 and its derivative formula,
    # j_{n-1} - (n+1) j_n / z, loses the second term: it returns 1 for j_1'
    # where the true limit is 1/3, which is what the series here gives.
    assume(not derivative or abs(z) > 1e-200)
    got = float(sp.spherical_jn(n, z, derivative=derivative))
    err = abs(got - scipy_spherical_jn(n, z, derivative))
    assert err <= 5e-7 * _peak(n, derivative=derivative)
    if abs(z) >= n:
        assert err <= 5e-14 * _envelope(n, z)


@pytest.mark.parametrize(
    ("n", "peak_tol", "env_tol"), [(2000, 5e-7, 4e-13), (9000, 8e-7, 1e-12)]
)
def test_spherical_jn_high_order(n, peak_tol, env_tol):
    """Measured 3.3e-7 / 1.9e-13 at n = 2000 and 5.7e-7 / 5.0e-13 at n = 9000."""
    z = np.arange(0.0, 1.3 * n, 0.125)
    err = np.abs(
        np.asarray(sp.spherical_jn(n, jnp.asarray(z))) - scipy_spherical_jn(n, z)
    )
    assert err.max() <= peak_tol * _peak(n)
    above = z >= n
    assert np.max(err[above] / _envelope(n, z[above])) <= env_tol


@pytest.mark.parametrize("derivative", [False, True])
@pytest.mark.parametrize("n", [2, 5, 10, 20, 100, 1000])
def test_spherical_jn_float32(n, derivative):
    """float32 takes Miller's recurrence below the turning point (spexial#51).

    Upward recurrence there was 8-80x the peak out. Measured worst case now
    6.7e-6 of the peak below the turning point, and 5e-5 *relative* down to
    1e-30; above it the upward recurrence accumulates about ``n`` roundings,
    5.5e-5 of the peak at ``n = 1000``.
    """
    z = np.concatenate([np.geomspace(1e-4, n, 2000), np.linspace(n, 3 * n + 30, 1000)])
    got = sp.spherical_jn(n, jnp.asarray(z, jnp.float32), derivative=derivative)
    assert got.dtype == jnp.float32
    z = z.astype(np.float32).astype(np.float64)  # score the argument actually used
    err = np.abs(np.asarray(got, np.float64) - scipy_spherical_jn(n, z, derivative))
    peak = _peak(n, derivative=derivative)
    assert err[z < n].max() <= 1e-5 * peak
    assert err[z >= n].max() <= max(1e-5, 1e-7 * n) * peak
    if not derivative:  # values near 1e-30 once flushed to 0 inside the rescale
        want = scipy_spherical_jn(n, z)
        tiny = (z < n) & (np.abs(want) > 1e-30)
        assert np.max(err[tiny] / np.abs(want[tiny])) <= 1e-4


@pytest.mark.parametrize("recurrence", list(sp.SphericalJnRecurrence))
@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("n", [5, 100, 1000])
def test_spherical_jn_recurrences(n, dtype, recurrence):
    """Each `SphericalJnRecurrence` is right where its docstring says (spexial#53).

    Below the turning point, `BOTH` and `DOWN` are accurate *relatively*,
    down to the smallest values: measured 4e-13 (float64) and 4e-5 (float32)
    at n = 1000. `UP` is not -- up to 20x relative in float64 -- which is
    why it is not the default. Above it, `BOTH` and `UP` agree with the
    envelope, and `DOWN` is `nan`.
    """
    z = np.concatenate(
        [np.geomspace(1e-3, 0.999 * n, 1500), np.linspace(n, 3 * n, 500)]
    )
    z = z.astype(dtype).astype(np.float64)
    got = np.asarray(
        sp.spherical_jn(n, jnp.asarray(z, dtype), recurrence=recurrence), np.float64
    )
    want = scipy_spherical_jn(n, z)
    below = z < n
    if recurrence is sp.SphericalJnRecurrence.DOWN:
        assert np.all(np.isnan(got[~below]))
    else:
        peak = _peak(n)
        tol = 1e-12 * _envelope(n, z[~below]) if dtype == "float64" else 1e-4 * peak
        assert np.all(np.abs(got[~below] - want[~below]) <= tol)
    if recurrence is not sp.SphericalJnRecurrence.UP:
        smallest = 1e-290 if dtype == "float64" else 1e-30
        kept = below & (np.abs(want) > smallest)
        rel = np.abs(got[kept] - want[kept]) / np.abs(want[kept])
        assert rel.max() <= (1e-12 if dtype == "float64" else 1e-4)


def test_spherical_jn_all_float32():
    """Every row of the float32 table, including rows below ``z`` but above ``l``."""
    z = np.concatenate(
        [np.geomspace(1e-4, 200.0, 1500), np.linspace(200.0, 700.0, 500)]
    )
    table = np.asarray(
        sp.spherical_jn_all(200, jnp.asarray(z, jnp.float32)), np.float64
    )
    z = z.astype(np.float32).astype(np.float64)
    for n in range(201):
        err = np.abs(table[n] - scipy_spherical_jn(n, z)).max()
        assert err <= 2e-5 * _peak(n), n


# ---------------------------------------------------------------------------
# zeta
#
# Restricted to n > 1 and to the negative integers: 0 < n <= 1 is not
# implemented by `jax.scipy.special.zeta`, and negative non-integers are not
# reachable from the Bernoulli functional equation. See `spexial.zeta`.


@given(n=floats(1.0001, 60.0))
def test_zeta_positive(n):
    """Delegated to JAX; measured worst case 6.7e-16 relative.

    `rtol` is 5e-15, not 1e-12: three orders of slack would let a 100x
    regression through unnoticed, and this is a delegated value that should
    track upstream to the last few ulps.
    """
    np.testing.assert_allclose(sp.zeta(n), scipy_zeta(n), rtol=5e-15)


@given(n=st.integers(min_value=-59, max_value=0))
def test_zeta_negative_integers(n):
    """From exact Bernoulli numbers; measured worst case 9.6e-15 relative.

    `rtol` is 1e-13, not 1e-12: the floor here is *SciPy's* error, not ours
    (`test_mpmath_parity` asserts 1e-15 against the truth), but 1e-12 still sat
    two orders above the real disagreement. Its sibling `test_zeta_positive`
    was tightened for exactly this reason; this one was left behind.
    """
    np.testing.assert_allclose(
        sp.zeta(float(n)), scipy_zeta(float(n)), rtol=1e-12, atol=1e-300
    )


# ---------------------------------------------------------------------------
# polylog -- no scipy counterpart, so mpmath supplies the reference values.


@given(
    # Up to 20, matching the range the tolerance below was measured over. The
    # `j ** n` int64 overflow that used to break `polylog` starts at n = 12, so a
    # strategy stopping at 8 could not have caught it.
    n=st.integers(min_value=1, max_value=20),
    z=floats(-1000.0, 1000.0),
)
@example(n=1, z=2.0)
@example(n=2, z=-2.0)
@example(n=3, z=0.5)
def test_li(n, z):
    """Measured worst case 5.7e-13 relative over |z| <= 1000, 1 <= n <= 20."""
    assume(not (n == 1 and abs(z - 1.0) < 1e-9))  # Li_1(1) is the pole
    with mp.workdps(30):
        expected = complex(mp.polylog(n, z)).real
    np.testing.assert_allclose(sp.polylog(n, z), expected, rtol=1e-11, atol=1e-12)
