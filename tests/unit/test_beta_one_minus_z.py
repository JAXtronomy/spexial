"""Unit tests for `spexial.incomplete_beta` given ``one_minus_z``.

Near :math:`z = 1`, ``1 - z`` formed from a rounded ``z`` keeps only the digits
``z`` holds, and :math:`B(a, b, z)` behaves like :math:`(1-z)^b` there. The
points here are :math:`z = x/(1+x)` and :math:`1 - z = 1/(1+x)`, each computed
from ``x`` to full precision, as a caller with a radius ``x`` would, against
mpmath at the exact ``x``.
"""

import jax
import jax.numpy as jnp
import mpmath as mp
import numpy as np
import pytest

import spexial as sp

# One (a, b) or more on each path: the series, the continued fraction with
# reflection (large b, and large a with b >= 0.1), `_large_a`, `_negative_b`,
# and the closed form at a == 1.
CASES = [
    (2.0, 0.5),
    (2.0, 0.0),
    (0.5, -3.0),
    (2.0, 20.0),
    (0.5, 300.0),
    (20.0, -1.0),
    (20.0, 0.05),
    (150.0, 0.5),
    (2.0, -8.0),
    (1.0, -0.5),
    (1.0, 2.5),
]
# At x = 1.42, 1 - z is near 0.42, where XLA's log1p loses digits (see `_log1m`).
XS = [0.3, 1.42, 3.0, 1e4, 1e8, 1e14]

# Each tolerance is over twice the route's own worst error near the test
# points, the part another libm or XLA version can move; the inputs round the
# same everywhere. At (150, 0.5) one ulp of ``ln z`` costs ``a |ln z| eps``.
TOL_VALUE = 1e-13
TOL_DX = 4e-14
TOL_AGREE = 1e-13
TOL_F32 = 5e-5


def _mp_b(a, b, x):
    """``B(a, b, x / (1 + x))`` by mpmath at the exact ``x``.

    For ``b >= 1`` above the switch point by the complement, which converges
    fast there, as in `test_beta_regimes`; below ``b = 1`` the complete
    ``B(a, b) ~ 1/b`` would cancel against it.
    """
    a, b, x = mp.mpf(a), mp.mpf(b), mp.mpf(x)
    z, w = x / (1 + x), 1 / (1 + x)
    if b >= 1 and z >= (a + 1) / (a + b + 2):
        return mp.beta(a, b) - mp.betainc(b, a, 0, w)
    return mp.betainc(a, b, 0, z)


def _b_of_x(a, b, x):
    """``B(a, b, z)`` with ``z`` and ``1 - z`` each formed from ``x``."""
    return sp.incomplete_beta(a, b, x / (1 + x), one_minus_z=1 / (1 + x))


@pytest.mark.parametrize(("a", "b"), CASES)
@pytest.mark.parametrize("traced", [False, True])
def test_matches_mpmath_near_z_eq_1(a, b, traced):
    """Full precision as ``z -> 1``, on every path, concrete or traced.

    Without ``one_minus_z`` the error at ``x = 1e14`` is over ``6e-3`` here
    (at ``(2, -8)``), the rounding of ``z`` times ``|b|`` and more.
    """
    fn = jax.jit(_b_of_x) if traced else _b_of_x
    got = [float(fn(a, b, jnp.asarray(x))) for x in XS]
    with mp.workdps(40):
        expect = [float(_mp_b(a, b, x)) for x in XS]
    np.testing.assert_allclose(got, expect, rtol=TOL_VALUE)


def test_large_a_below_its_split_point():
    """``_large_a`` uses ``one_minus_z`` below its split point at ``a/(a+2)`` too.

    At ``(1000, -50)`` the split is at ``x = 500``. Just below it the front
    factor ``(1-z)^b`` scales the rounding of a ``1 - z`` formed from ``z`` by
    ``|b| x``: over ``7e-13`` from ``z`` alone at these points, against under
    ``1e-13`` with ``one_minus_z`` across ``x`` from 100 to 495.
    """
    xs = [440.0, 460.0, 490.0]
    got = [float(_b_of_x(1000.0, -50.0, jnp.asarray(x))) for x in xs]
    with mp.workdps(50):
        expect = [float(_mp_b(1000.0, -50.0, x)) for x in xs]
    np.testing.assert_allclose(got, expect, rtol=2e-13)


@pytest.mark.parametrize(("a", "b"), CASES)
def test_agrees_with_z_alone_where_z_holds_the_digits(a, b):
    """With ``one_minus_z = 1 - z`` it is the same function, away from z = 1."""
    z = jnp.asarray([1e-6, 0.1, 0.3, 0.5, 0.7, 0.9])
    np.testing.assert_allclose(
        sp.incomplete_beta(a, b, z, one_minus_z=1.0 - z),
        sp.incomplete_beta(a, b, z),
        rtol=TOL_AGREE,
    )


def test_log_one_minus_z_below_one_half_avoids_log1p():
    """Below z = 1/2, ``log(1 - z)`` comes from `_log1m` of ``z``, as without it.

    XLA's ``log1p(-z)`` in jax 0.10.2 loses digits for ``z`` from about 0.3 to
    0.42, and ``b`` multiplies them: the value at ``(1, -500)`` and the
    ``z``-derivative at ``(3, 1000)`` would be off by over ``1e-12``. Without
    ``one_minus_z`` that derivative is ``z^2 (1-z)^999`` with ``1 - z`` rounded,
    and with it ``exp(999 log(1 - z))``. Both are within ``0.45 |b| eps`` of
    mpmath here, but they round differently, so each is checked against mpmath
    to ``|b| eps`` rather than against the other.
    """
    z = jnp.linspace(0.31, 0.41, 11)
    np.testing.assert_allclose(
        sp.incomplete_beta(1.0, -500.0, z, one_minus_z=1.0 - z),
        sp.incomplete_beta(1.0, -500.0, z),
        rtol=TOL_AGREE,
    )
    eps = float(jnp.finfo(z.dtype).eps)
    with mp.workdps(40):
        dz = [float(t**2 * (1 - t) ** 999) for t in map(mp.mpf, z.tolist())]
    with_w = jax.grad(lambda z: sp.incomplete_beta(3.0, 1000.0, z, one_minus_z=1 - z))
    alone = jax.grad(lambda z: sp.incomplete_beta(3.0, 1000.0, z))
    for grad in (with_w, alone):
        np.testing.assert_allclose(jax.vmap(grad)(z), dz, rtol=1000 * eps)


@pytest.mark.parametrize(("a", "b"), CASES)
@pytest.mark.parametrize("traced", [False, True])
def test_x_derivative_matches_the_integrand(a, b, traced):
    """``d/dx`` through both ``z`` and ``1 - z``: ``z^(a-1) (1-z)^(b-1) / (1+x)^2``."""
    grad = jax.grad(_b_of_x, argnums=2)
    fn = jax.jit(grad) if traced else grad
    got = [float(fn(a, b, jnp.asarray(x))) for x in XS]
    with mp.workdps(40):
        expect = []  # at (0.5, 300) from x = 1e4 on, 0 by underflow on both sides
        for x in XS:
            xm = mp.mpf(x)
            zm, wm = xm / (1 + xm), 1 / (1 + xm)
            expect.append(float(zm ** (a - 1) * wm ** (b - 1) / (1 + xm) ** 2))
    np.testing.assert_allclose(got, expect, rtol=TOL_DX)


def test_value_from_value_and_grad_uses_one_minus_z():
    """The derivative rule's value is the plain call's, ``one_minus_z`` used."""
    x = jnp.asarray(1e14)
    value, _ = jax.value_and_grad(_b_of_x, argnums=2)(2.0, -8.0, x)
    np.testing.assert_allclose(value, _b_of_x(2.0, -8.0, x), rtol=TOL_AGREE)


def test_x_derivative_at_large_a():
    """At ``a = 2000`` and ``x = 1e8``, ``ln z`` in ``z^(a-1)`` comes from ``1 - z``.

    From a rounded ``z`` it would carry ``a`` times that rounding, over ``5e-14``.
    """
    a, b, x = 2000.0, 0.5, 1e8
    got = jax.grad(_b_of_x, argnums=2)(a, b, jnp.asarray(x))
    with mp.workdps(40):
        xm = mp.mpf(x)
        expect = (xm / (1 + xm)) ** (a - 1) * (1 + xm) ** (1 - b) / (1 + xm) ** 2
    np.testing.assert_allclose(float(got), float(expect), rtol=TOL_DX)


@pytest.mark.parametrize(("a", "b"), CASES)
@pytest.mark.parametrize("x", [3.0, 1e8])
@pytest.mark.parametrize("mode", [jax.grad, jax.jacfwd])
def test_parameter_derivatives_match_mpmath(a, b, x, mode):
    """The ``a``- and ``b``-derivatives near z = 1, in both modes."""
    got = mode(_b_of_x, argnums=(0, 1))(a, b, jnp.asarray(x))
    with mp.workdps(40):
        expect = (
            mp.diff(lambda t: _mp_b(t, b, x), a),
            mp.diff(lambda t: _mp_b(a, t, x), b),
        )
    np.testing.assert_allclose(
        [float(g) for g in got], [float(e) for e in expect], rtol=TOL_VALUE
    )


@pytest.mark.parametrize("a", [200.0, 1000.0])
@pytest.mark.parametrize("b", [-2.0, 0.0, 0.5])
def test_float32_at_large_a(a, b):
    """In float32 at large ``a``, finite and to about float32 precision.

    Near z = 1 at large ``a`` the tail's binomial coefficients
    ``(1-a)_m / m!`` overflow float32 from ``a`` of about 133; `_expand_parts`
    carries them scaled, so they stay bounded.
    """
    x = jnp.asarray([1e2, 1e5], jnp.float32)
    got = _b_of_x(a, b, x)
    assert got.dtype == jnp.float32
    grads = jax.vmap(jax.grad(_b_of_x, argnums=(0, 1)), in_axes=(None, None, 0))(
        jnp.float32(a), jnp.float32(b), x
    )
    with mp.workdps(40):
        xs = [float(xi) for xi in x]
        expect = [float(_mp_b(a, b, xi)) for xi in xs]
        expect_da = [float(mp.diff(lambda t, xi=xi: _mp_b(t, b, xi), a)) for xi in xs]
        expect_db = [float(mp.diff(lambda t, xi=xi: _mp_b(a, t, xi), b)) for xi in xs]
    np.testing.assert_allclose(np.asarray(got, np.float64), expect, rtol=TOL_F32)
    np.testing.assert_allclose(
        np.asarray(grads[0], np.float64), expect_da, rtol=TOL_F32
    )
    np.testing.assert_allclose(
        np.asarray(grads[1], np.float64), expect_db, rtol=TOL_F32
    )


@pytest.mark.parametrize(
    ("a", "b"),
    [
        (2.0, 0.5),
        (2.0, -1.0),
        (20.0, -1.0),
        (20.0, 0.5),
        (150.0, 0.5),
        (1000.0, 0.5),
        (1.0, -0.5),
    ],
)
def test_pole_only_at_one_minus_z_eq_0(a, b):
    """``z`` rounds to 1 long before ``1 - z`` reaches 0, where the value is finite.

    Only ``one_minus_z == 0`` is the endpoint: there the result is what
    ``z = 1`` gives without it, the complete ``B(a, b)`` or the pole. Where
    ``z`` has rounded to 1, the second ``x``-derivative stays finite.
    """
    w = 1e-20
    got = sp.incomplete_beta(a, b, 1.0, one_minus_z=w)
    with mp.workdps(40):
        expect = mp.betainc(a, b, 0, 1 - mp.mpf(w))
    np.testing.assert_allclose(float(got), float(expect), rtol=TOL_VALUE)
    np.testing.assert_array_equal(
        sp.incomplete_beta(a, b, 1.0, one_minus_z=0.0), sp.incomplete_beta(a, b, 1.0)
    )
    grad = jax.grad(sp.incomplete_beta, argnums=(0, 1))
    np.testing.assert_array_equal(grad(a, b, 1.0, one_minus_z=0.0), grad(a, b, 1.0))
    d2x = jax.grad(jax.grad(_b_of_x, argnums=2), argnums=2)
    assert jnp.isfinite(d2x(a, b, jnp.asarray(1e17)))


@pytest.mark.parametrize(("w", "dtype"), [(1e-40, jnp.float32), (1e-310, jnp.float64)])
@pytest.mark.parametrize("b", [-0.5, 0.0, 0.5])
def test_subnormal_one_minus_z_is_the_endpoint(w, dtype, b):
    """A subnormal ``one_minus_z`` gives the ``z = 1`` value, eager or jitted.

    XLA flushes it to 0 at run time but not when it folds a constant ``w``
    closed over by `jit`, which gave a finite wrong value or ``nan``.

    Jitted, the traced ``a`` and ``b`` compile another graph, which can differ
    from the eager one by an ulp.
    """
    w, one = jnp.asarray(w, dtype), jnp.asarray(1.0, dtype)
    expect = sp.incomplete_beta(2.0, b, one, one_minus_z=jnp.zeros((), dtype))
    closed = jax.jit(lambda a, b: sp.incomplete_beta(a, b, one, one_minus_z=w))
    assert sp.incomplete_beta(2.0, b, one, one_minus_z=w) == expect
    np.testing.assert_allclose(closed(2.0, b), expect, rtol=4 * jnp.finfo(dtype).eps)


@pytest.mark.parametrize("w", [0.0, 1e-310])
def test_x_derivative_at_the_endpoint(w):
    """At and below the smallest normal ``one_minus_z`` its tangent is kept.

    ``d/dw B(2, 1, 1 - w) = -(1 - w)``, which is -1 there.
    """
    d_w = jax.grad(lambda w: sp.incomplete_beta(2.0, 1.0, 1 - w, one_minus_z=w))
    assert d_w(jnp.asarray(w)) == -1.0


@pytest.mark.parametrize(
    ("a", "b", "w"),
    [(2.0, 0.49, 1e-30), (2.0, 0.49, 1e-89), (0.5, 0.45, 1e-60), (20.0, 0.09, 1e-150)],
)
@pytest.mark.parametrize("mode", [jax.grad, jax.jacfwd])
def test_b_then_w_derivative_at_tiny_w(a, b, w, mode):
    """``d/dw dB/db = -w^(b-1) (1-w)^(a-1) ln w``, however small ``w`` is.

    For ``0 < b + m < 1/2`` the series' step with ``|b + m|`` small has its
    own form; as ``delta expm1(y) / y`` its ``w``-derivative cancelled,
    which ``1 - z`` from ``z`` kept above ``eps`` but ``one_minus_z`` does
    not: at ``(2, 0.49, 1e-30)`` it was off by ``1e-4``.
    """
    f = lambda b, w: sp.incomplete_beta(a, b, 1 - w, one_minus_z=w)
    got = mode(mode(f, argnums=0), argnums=1)(b, jnp.asarray(w))
    with mp.workdps(40):
        wm = mp.mpf(w)
        expect = -(wm ** (b - 1)) * (1 - wm) ** (a - 1) * mp.log(wm)
    np.testing.assert_allclose(float(got), float(expect), rtol=TOL_VALUE)


@pytest.mark.parametrize(
    ("a", "b", "w"), [(2.0, 0.3, 1e-200), (20.0, -0.2, 1e-238), (1.0, -0.3, 1e-200)]
)
@pytest.mark.parametrize("outer", [jax.grad, jax.jacfwd])
def test_w_then_b_derivative_at_tiny_w(a, b, w, outer):
    """``one_minus_z`` then ``b``, where ``(b - 1) w^(b-2)`` overflows.

    The power's derivative in its base is ``inf`` there, and a forward-mode
    outer pass multiplied it by the base's zero tangent: ``nan``.
    """
    f = lambda b, w: sp.incomplete_beta(a, b, 1 - w, one_minus_z=w)
    got = outer(jax.grad(f, argnums=1), argnums=0)(b, jnp.asarray(w))
    with mp.workdps(40):
        wm = mp.mpf(w)
        expect = -(wm ** (b - 1)) * (1 - wm) ** (a - 1) * mp.log(wm)
    np.testing.assert_allclose(float(got), float(expect), rtol=TOL_VALUE)


@pytest.mark.parametrize(
    ("a", "b"),
    [(2.0, 0.3), (2.0, -0.3), (0.5, 0.45), (8.0, 0.05), (20.0, 0.09), (50.0, -0.3)],
)
@pytest.mark.parametrize(
    ("dtype", "k_max", "rtol"),
    [(jnp.float64, 15, TOL_VALUE), (jnp.float32, 6.5, TOL_F32)],
)
def test_z_alone_through_the_near_pole_step(a, b, dtype, k_max, rtol):
    """Without ``one_minus_z``, the value and first derivatives near ``z = 1``.

    At ``z = 1 - 10^-k`` these cases take the near-pole step's form for
    ``|s delta| > 1/2``, which ``z`` alone reaches too.
    """
    z = jnp.asarray(1 - 10.0 ** -np.linspace(1, k_max, 5), dtype)
    a_, b_ = jnp.asarray(a, dtype), jnp.asarray(b, dtype)
    got = jax.vmap(jax.value_and_grad(sp.incomplete_beta, (0, 1, 2)), (None, None, 0))(
        a_, b_, z
    )
    got = np.stack([got[0], *got[1]])
    with mp.workdps(40):
        expect = np.array(
            [
                [
                    float(mp.betainc(a, b, 0, zi)),
                    float(mp.diff(lambda t, zi=zi: mp.betainc(t, b, 0, zi), a)),
                    float(mp.diff(lambda t, zi=zi: mp.betainc(a, t, 0, zi), b)),
                    float(zi ** (a - 1) * (1 - zi) ** (b - 1)),
                ]
                for zi in map(mp.mpf, np.asarray(z, float))
            ]
        ).T
    np.testing.assert_allclose(got, expect, rtol=rtol)


def test_float16_subnormal_is_not_the_endpoint():
    """Half precision is evaluated in float32, where its subnormals are normal."""
    w = jnp.asarray(3.052e-5, jnp.float16)
    got = sp.incomplete_beta(2.0, -0.5, jnp.asarray(1.0, jnp.float16), one_minus_z=w)
    with mp.workdps(30):
        expect = mp.betainc(2, -0.5, 0, 1 - mp.mpf(float(w)))
    np.testing.assert_allclose(
        float(got), float(expect), rtol=float(jnp.finfo(w.dtype).eps)
    )


@pytest.mark.parametrize("b", [1.0, 2.5])
def test_b_then_x_derivative_at_the_a_eq_1_endpoint(b):
    """At ``a == 1`` and ``one_minus_z == 0`` it is 0, not ``nan``."""

    def f(b, t):
        return sp.incomplete_beta(1.0, b, 1.0 - t, one_minus_z=t)

    assert jax.grad(jax.grad(f, argnums=0), argnums=1)(b, 0.0) == 0.0


def test_z_tangent_below_one_half_w_tangent_above():
    """``z``'s tangent counts below ``z = 1/2``, minus ``one_minus_z``'s above."""
    a, b = 2.0, 0.5

    def integrand(z):
        return z ** (a - 1) * (1 - z) ** (b - 1)

    d_z = jax.grad(sp.incomplete_beta, argnums=2)
    d_w = jax.grad(lambda z, w: sp.incomplete_beta(a, b, z, one_minus_z=w), 1)
    np.testing.assert_allclose(
        d_z(a, b, 0.3, one_minus_z=0.7), integrand(0.3), rtol=TOL_DX
    )
    np.testing.assert_allclose(d_w(0.8, 0.2), -integrand(0.8), rtol=TOL_DX)
    assert d_z(a, b, 0.8, one_minus_z=0.2) == 0.0
    assert d_w(0.3, 0.7) == 0.0


@pytest.mark.parametrize("traced", [False, True])
@pytest.mark.parametrize(
    ("a", "b", "w", "dtype"),
    [
        (0.5, -3.0, 1e-300, jnp.float64),
        (0.5, -3.0, 1.1e-103, jnp.float64),
        (1.0, -3.0, 1e-300, jnp.float64),
        (3.0, -4.9, 1e-10, jnp.float32),
        (3.0, -4.9, 8.8e-9, jnp.float32),
    ],
)
def test_series_past_the_float_range_is_inf(a, b, w, dtype, traced):
    """A ``one_minus_z`` small enough for ``w^b`` to overflow gives ``inf``.

    The value and gradients are those of the pole: ``inf`` and 0, not ``nan``.
    At 1.1e-103 and 8.8e-9 only the value overflows, not ``(2w)^b``.
    """
    w = jnp.asarray(w, dtype)

    def f(a, b):
        return sp.incomplete_beta(a, b, 1 - w, one_minus_z=w)

    f = jax.jit(f) if traced else f
    assert f(a, b) == jnp.inf
    assert jax.grad(f, argnums=(0, 1))(a, b) == (0.0, 0.0)


@pytest.mark.parametrize(("b", "dtype"), [(-2.0, np.float32), (-1.2, np.float64)])
def test_series_has_no_nan_where_w_to_the_b_overflows(b, dtype):
    """No ``nan`` in the few hundred ulp of ``w`` where ``(2w)^b`` overflows.

    Short of that the value can still be finite: at ``b = -1/ln 2``, where it is
    nearest ``(2w)^b``, and ``(2w)^b`` of half the float maximum, it is about
    0.94 times the maximum.
    """
    big = float(np.finfo(dtype).max)
    b_min = float(-1 / np.log(2.0))
    w_fine = jnp.asarray(0.5 * (0.5 * big) ** (1 / b_min), dtype)
    assert jnp.isfinite(sp.incomplete_beta(2.0, b_min, 1 - w_fine, one_minus_z=w_fine))
    w_star = np.asarray(0.5 * big ** (1 / b), dtype)
    ints = np.int32 if dtype == np.float32 else np.int64
    w = jnp.asarray((w_star.view(ints) + np.arange(-300, 301, dtype=ints)).view(dtype))
    got = sp.incomplete_beta(2.0, b, 1 - w, one_minus_z=w)
    assert not jnp.any(jnp.isnan(got))


@pytest.mark.parametrize("dtype", [jnp.float16, jnp.bfloat16])
def test_half_precision(dtype):
    """Half precision is evaluated in float32 and rounded once, as without it."""
    x = jnp.asarray([3.0, 1e3], dtype)
    got = _b_of_x(2.0, -0.5, x)
    assert got.dtype == dtype
    expect = _b_of_x(2.0, -0.5, x.astype(jnp.float64))
    np.testing.assert_allclose(
        np.asarray(got, np.float64), expect, rtol=float(jnp.finfo(dtype).eps)
    )


@pytest.mark.parametrize(
    ("z", "w"),
    [
        (jnp.float32(1.0), 0),
        (1.0, 0),
        (jnp.float32(0.75), jnp.float64(0.25)),
    ],
)
def test_one_minus_z_promotes_as_z_plus_w_would(z, w):
    """For a floating ``z``, ``one_minus_z`` promotes as ``z + w`` would."""
    got = sp.incomplete_beta(2.0, 0.5, z, one_minus_z=w)
    like = jnp.asarray(z) + w
    assert (got.dtype, got.weak_type) == (like.dtype, like.weak_type)


def test_integer_z_becomes_the_default_float_before_w_promotes():
    """An integer ``z`` is the default float, so float32 ``w`` does not set the type."""
    got = sp.incomplete_beta(2.0, 0.5, 1, one_minus_z=jnp.float32(0.0))
    like = jnp.asarray(1, jnp.result_type(float)) + jnp.float32(0.0)
    assert (got.dtype, got.weak_type) == (like.dtype, like.weak_type)
