"""Unit tests for `spexial.sech`."""

import jax
import jax.numpy as jnp
import mpmath as mp
import numpy as np
import pytest

import spexial as sp


@pytest.fixture(autouse=True)
def _fifty_digits():
    """Reference values at 50 digits, without changing mpmath for other tests."""
    with mp.workdps(50):
        yield


def _true(x):
    """`sech` and its derivative at `x`, at 50 digits."""
    xm = mp.mpf(float(x))
    return mp.sech(xm), -mp.sech(xm) * mp.tanh(xm)


def _rel(got, true):
    return float(abs((mp.mpf(float(got)) - true) / true))


@pytest.mark.parametrize(
    "x",
    [
        jnp.asarray([0, 1, 3], dtype="int8"),
        jnp.asarray([0, 1, 3], dtype="uint8"),
        jnp.asarray([0, 1, 3], dtype="int32"),
        jnp.asarray([0, 1, 3], dtype="int64"),
        jnp.asarray([True, False, True]),
        2,
    ],
)
def test_integer_and_bool_input_gives_a_strong_float(x):
    """An integer or bool becomes a real float, not a truncated or weak one.

    Left to `jnp.exp`, a Python int would stay weakly typed, which silently takes
    the dtype of whatever it meets next, and bool and the narrower integer types
    would give float32 instead of float64.
    """
    got = sp.sech(x)
    assert got.dtype == jnp.result_type(float)
    assert not got.weak_type
    want = [float(mp.sech(mp.mpf(float(v)))) for v in np.ravel(np.asarray(x))]
    np.testing.assert_allclose(np.ravel(got), want, rtol=4e-15)
    # The conversion must also work while tracing.
    assert jax.jit(sp.sech)(x).dtype == jnp.result_type(float)


def test_integer_input_without_x64_is_a_strong_float32():
    """With x64 off, integer and bool input give a strong float32.

    A hard-coded float64 would be identical under the suite, which pins x64, and
    wrong here.
    """
    # `jax.enable_x64` is not in the oldest supported jax.
    jax.config.update("jax_enable_x64", False)  # noqa: FBT003
    try:
        for x in (2, jnp.asarray([0, 1, 3]), jnp.asarray([True, False])):
            out = sp.sech(x)
            assert (out.dtype, out.weak_type) == (jnp.float32, False)
    finally:
        jax.config.update("jax_enable_x64", True)  # noqa: FBT003


@pytest.mark.parametrize("dtype", ["bfloat16", "float64"])
@pytest.mark.parametrize(
    ("x", "value", "grad"),
    [
        (-0.0, 1.0, 0.0),
        (jnp.inf, 0.0, 0.0),
        (-jnp.inf, 0.0, 0.0),
        (jnp.nan, jnp.nan, jnp.nan),
    ],
)
def test_special_arguments(x, value, grad, dtype):
    """`sech(-0.0)` is 1, the limits at infinity are 0, and `nan` stays.

    `tanh` saturates, so the gradient at infinity is 0, not `nan`. Compared as
    float64, because `np.testing` mishandles a bfloat16 `nan`.
    """
    xa = jnp.asarray(x, dtype=dtype)
    _, tangent = jax.jvp(sp.sech, (xa,), (jnp.ones_like(xa),))
    for got, want in (
        (sp.sech(xa), value),
        (jax.grad(sp.sech)(xa), grad),
        (tangent, grad),
    ):
        np.testing.assert_array_equal(np.asarray(got, dtype=float), want)


@pytest.mark.parametrize(
    ("dtype", "x"),
    [
        ("float16", 20.0),
        ("bfloat16", -800.0),
    ],
)
def test_half_dtype_second_derivative_vanishes_beyond_overflow(dtype, x):
    """Past the overflow of `exp(|x|)` the second derivative is 0, not `nan`.

    Computed in float32, the overflow is at 88.7 in both float16 and bfloat16;
    the float16 result has rounded to 0 well before that, from about 18.
    """
    xj = jnp.asarray(x, dtype=dtype)
    assert float(jax.grad(jax.grad(sp.sech))(xj)) == 0.0


@pytest.mark.parametrize(
    ("x", "dtype"),
    [
        (jnp.asarray([1.0 + 1.0j, 2.0], dtype="complex64"), "complex64"),
        (jnp.asarray([2.0 + 0.0j], dtype="complex128"), "complex128"),
        (1.0 + 1.0j, "complex128"),
    ],
)
def test_complex_input_is_rejected(x, dtype):
    """`|x|` is not analytic: complex input would return sech of the modulus.

    Rejected by dtype, so a zero imaginary part is rejected too, and the same
    `ValueError` is raised while tracing.
    """
    with pytest.raises(ValueError, match=f"real x, got dtype {dtype}"):
        sp.sech(x)
    with pytest.raises(ValueError, match=f"real x, got dtype {dtype}"):
        jax.jit(sp.sech)(x)


# ---------------------------------------------------------------------------
# The reason this function exists: the gradient.


@pytest.mark.parametrize(
    ("dtype", "x"),
    [
        ("float64", 709.5),
        ("float64", 1e4),
        ("float64", 1e300),
        ("float32", 88.5),
        ("float32", 1e3),
        ("float32", 1e30),
        ("float16", 17.0),
        ("float16", 1e3),
        ("bfloat16", 88.5),
        ("bfloat16", 89.0),
        ("bfloat16", 1e3),
    ],
)
def test_beyond_underflow_value_and_gradient_vanish(dtype, x):
    """Past where the value is subnormal, value and gradient vanish, not just finite.

    `1 / cosh` has a `nan` gradient from ~710 (float64) and ~89 (float32).
    """
    tiny = float(jnp.finfo(dtype).tiny)
    for sign in (1.0, -1.0):
        xj = jnp.asarray(sign * x, dtype=dtype)
        assert abs(float(sp.sech(xj))) <= tiny
        assert abs(float(jax.grad(sp.sech)(xj))) <= tiny


# Per dtype: the range in |x| to test over (points whose true result is below
# `2 tiny` are skipped), and the tolerance, a few times the measured worst case.
# That worst case, for value and gradient together, is about 1.1e-15 in float64,
# 4.4e-7 in float32, 5e-4 in float16 and 4e-3 in bfloat16. The last two are
# computed in float32 and rounded back, so that is their rounding.
_GRIDS = {
    "float64": (1e-300, 709.0, 4e-15),
    "float32": (1e-30, 88.0, 1e-6),
    "float16": (1e-4, 17.0, 2e-3),
    "bfloat16": (1e-4, 88.0, 1e-2),
}


@pytest.mark.parametrize("dtype", list(_GRIDS))
def test_value_and_gradient_over_the_whole_range(dtype):
    """A dense grid, both signs, so an error confined to a sub-range cannot hide.

    Run eagerly and under `jax.jit`, since a regression can exist only while
    tracing, where XLA also decides what to flush.
    """
    lo, hi, rtol = _GRIDS[dtype]
    tiny = float(jnp.finfo(dtype).tiny)
    pos = np.concatenate([np.geomspace(lo, 1.0, 40), np.linspace(1.0, hi, 300)])
    xj = jnp.asarray(np.concatenate([pos, -pos]), dtype=dtype)
    value = jax.jit(sp.sech)(xj)
    t = jnp.asarray(np.linspace(0.5, 2.0, xj.size), dtype=dtype)
    grad = jax.jit(lambda a, b: jax.jvp(sp.sech, (a,), (b,))[1])(xj, t)
    for xi, ti, v, g in zip(xj, t, value, grad, strict=True):
        sech_true, grad_true = _true(xi)
        grad_true *= mp.mpf(float(ti))
        if abs(sech_true) >= 2 * tiny:
            assert _rel(v, sech_true) < rtol, (dtype, float(xi))
        if abs(grad_true) >= 2 * tiny:
            assert _rel(g, grad_true) < rtol, (dtype, float(xi))


_DERIVATIVE_CASES = [
    (dtype, tol, order)
    for dtype, tol, orders in (
        ("float64", 8e-15, (2, 3, 4, 5)),
        ("float32", 1e-6, (2, 3, 4)),
    )
    for order in orders
]


@pytest.mark.parametrize(("dtype", "tol", "order"), _DERIVATIVE_CASES)
@pytest.mark.parametrize(
    "x", [-800.0, -4.0, -1.0, -0.3, -1e-3, 0.0, 1e-12, 1e-6, 1e-3, 0.3, 1.0, 4.0, 800.0]
)
def test_higher_derivatives(x, dtype, tol, order):
    """The rule is written in terms of `sech`, so every order is right.

    `x = 0` is the point that matters: a `where(x == 0, ...)` guard in the rule
    would give the right gradient and a wrong second derivative there, and
    AGENTS.md asks for the second and third at any guarded point. The odd orders
    vanish at zero, so the comparison is absolute there. The overflow of
    `exp(|x|)` is covered too: a rule that differentiated `sech.fun` instead of
    `sech` would give `nan` for the second derivative from |x| ~ 709. The
    smallest `tol` that passes is 2.7e-15 in float64 and 1.6e-7 in float32.
    """
    xj = jnp.asarray(x, dtype=dtype)
    f = sp.sech
    for _ in range(order):
        f = jax.grad(f)
    true = float(mp.diff(mp.sech, mp.mpf(float(xj)), order))
    np.testing.assert_allclose(f(xj), true, rtol=tol, atol=tol)


@pytest.mark.parametrize(
    ("dtype", "x"),
    [
        ("float64", 709.5),
        ("float64", 800.0),
        ("float64", 1e4),
        ("float32", 88.5),
        ("float32", 100.0),
        ("float32", 1e3),
        ("float16", 12.0),
        ("float16", 1e3),
        ("bfloat16", 88.5),
        ("bfloat16", 89.0),
        ("bfloat16", 1e3),
    ],
)
def test_forward_mode_beyond_underflow(dtype, x):
    """`jvp` beyond where the value underflows gives 0, for both signs.

    Reverse mode cannot see a term of the rule that does not depend on the
    tangent, so a constant or `nan` substituted there needs forward mode.
    """
    tiny = float(jnp.finfo(dtype).tiny)
    xj = jnp.asarray([x, -x], dtype=dtype)
    t = jnp.asarray([0.5, 2.0], dtype=dtype)
    value, tangent = jax.jvp(sp.sech, (xj,), (t,))
    assert np.all(np.abs(np.asarray(value)) <= tiny)
    assert np.all(np.abs(np.asarray(tangent)) <= tiny)


def test_float16_tail_runs_past_its_own_overflow():
    """Float16 is computed in float32: `exp(|x|)` overflows there at 88.7, not 11.09.

    So the subnormal result is returned, to the spacing of float16 subnormals
    (6e-8), well past 11.09 and out to about 18, in both signs; beyond that it
    rounds to 0. Recorded in `docs/reference/accuracy-and-domains.md`.
    """
    for sign in (1.0, -1.0):
        xj = jnp.asarray(sign * 12.0, dtype="float16")
        value, grad = _true(xj)
        assert abs(float(sp.sech(xj)) - float(value)) < 6e-8
        assert abs(float(jax.grad(sp.sech)(xj)) - float(grad)) < 6e-8
        assert float(sp.sech(jnp.asarray(sign * 20.0, dtype="float16"))) == 0


def test_float64_moderate_range():
    """The float64 range from 1e-8 to 3, both signs.

    The grid and the explicit points leave (2e-8, 1) and (1, 3.4) almost empty,
    which is where a branch for moderate |x| that is slightly wrong would hide.
    """
    pos = np.geomspace(1e-8, 3.0, 150)
    xj = jnp.asarray(np.concatenate([pos, -pos]))
    value = sp.sech(xj)
    grad = jax.vmap(jax.grad(sp.sech))(xj)
    for xi, v, g in zip(xj, value, grad, strict=True):
        sech_true, grad_true = _true(xi)
        assert _rel(v, sech_true) < 4e-15, float(xi)
        assert _rel(g, grad_true) < 4e-15, float(xi)


# ---------------------------------------------------------------------------
# The documented ceiling.


@pytest.mark.parametrize(
    ("dtype", "x", "rtol"),
    [
        ("float64", 708.7, 4e-15),
        ("float64", 709.08, 4e-15),
        ("float64", -709.08, 4e-15),  # a flushed `exp(x)` here: eager only
        ("float32", 87.7, 1e-6),
        ("float32", 88.02, 1e-6),
        ("float32", -88.02, 1e-6),
        ("float16", 10.39, 5e-3),
        ("bfloat16", 88.0, 2e-2),
    ],
)
@pytest.mark.parametrize("wrap", [lambda f: f, jax.jit], ids=["eager", "jit"])
def test_value_just_above_the_smallest_normal_is_not_flushed(dtype, x, rtol, wrap):
    """The true value is between `tiny` and `2 tiny` here, and is returned.

    A form built on `exp(-|x|)` has a subnormal intermediate there, which XLA
    flushes to give 0 (in float64, float32 and bfloat16). `2 / (e + 1/e)` with
    `e = exp(|x|)` flushes no result: its one subnormal intermediate, `1/e`, is
    added to a far larger `e`. The second point of each of the first two dtypes
    sits within 1% of the cut-off, so a guard that zeroes the result slightly
    early fails here.
    """
    xj = jnp.asarray(x, dtype=dtype)
    tiny = float(jnp.finfo(dtype).tiny)
    sech_true, grad_true = _true(xj)
    assert tiny <= sech_true < 2 * tiny
    assert _rel(wrap(sp.sech)(xj), sech_true) < rtol
    assert _rel(wrap(jax.grad(sp.sech))(xj), grad_true) < rtol


@pytest.mark.parametrize(("dtype", "x"), [("float64", 1e-310), ("float32", 1e-40)])
def test_gradient_at_a_subnormal_argument_is_flushed(dtype, x):
    """The gradient at a subnormal `x` may be zero where the truth is `-x`.

    XLA flushes the subnormal operand. The absolute error is below `tiny`, and
    this is recorded as a ceiling in `docs/reference/accuracy-and-domains.md`.
    """
    xj = jnp.asarray(x, dtype=dtype)
    assert abs(float(jax.grad(sp.sech)(xj)) + x) <= np.finfo(dtype).tiny


def test_half_tangent_is_computed_in_float32():
    """Rounding sech(17.9) to float16 first gives -3.6e-3, not the true -2.0e-3."""
    x, dx = jnp.float16(17.9), jnp.float16(6e4)
    expect = -float(np.tanh(float(x)) / np.cosh(float(x)) * float(dx))
    _, tangent = jax.jvp(sp.sech, (x,), (dx,))
    assert tangent.dtype == jnp.float16
    assert float(tangent) == pytest.approx(expect, rel=2e-3)


def test_forward_mode_accepts_python_scalars():
    """`jvp` and `jacfwd` hand the rule a bare Python float, and its type stays weak."""
    expect = -float(np.tanh(0.5) / np.cosh(0.5))
    tangent = jax.jvp(sp.sech, (0.5,), (1.0,))[1]
    assert float(tangent) == pytest.approx(expect)
    assert tangent.weak_type
    assert sp.sech(0.5).weak_type
    assert float(jax.jacfwd(sp.sech)(0.5)) == pytest.approx(expect)


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32, jnp.float16, jnp.bfloat16])
def test_strict_dtype_promotion(dtype):
    """The half types are widened by `astype`, never by an implicit promotion."""
    x = jnp.asarray([0.5, 2.0], dtype)
    with jax.numpy_dtype_promotion("strict"):
        value, tangent = jax.jvp(sp.sech, (x,), (jnp.ones_like(x),))
        grad = jax.vmap(jax.grad(sp.sech))(x)
    assert sp.sech(x).dtype == value.dtype == tangent.dtype == grad.dtype == dtype
