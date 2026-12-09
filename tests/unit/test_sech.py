"""Unit tests for `spexial.sech`."""

import os
import subprocess
import sys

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


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64"])
def test_dtype_is_preserved(dtype):
    """A floating argument keeps its own width, and a Python float stays weak."""
    assert sp.sech(jnp.asarray([0.5, 3.0], dtype=dtype)).dtype == jnp.dtype(dtype)
    assert sp.sech(0.5).weak_type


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
    assert jax.vmap(sp.sech)(jnp.atleast_1d(x)).dtype == jnp.result_type(float)


def test_integer_input_without_x64_is_a_strong_float32():
    """With x64 off, integer and bool input give a strong float32, with no warning.

    Runs in a subprocess, because the suite pins `JAX_ENABLE_X64`. A hard-coded
    float64 would be identical under the suite and wrong here.
    """
    script = (
        "import jax.numpy as jnp, spexial as sp\n"
        "import warnings\n"
        "warnings.simplefilter('error')\n"
        "for x in (2, jnp.asarray([0, 1, 3]), jnp.asarray([True, False])):\n"
        "    out = sp.sech(x)\n"
        "    print(out.dtype, out.weak_type)\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "JAX_ENABLE_X64"}
    out = subprocess.run(  # noqa: S603
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert out.stdout.split("\n")[:3] == ["float32 False"] * 3, out.stdout


def test_shapes():
    """Empty and N-d arrays keep their shape and are evaluated elementwise."""
    assert sp.sech(jnp.zeros((0, 3))).shape == (0, 3)
    x = jnp.linspace(-3.0, 3.0, 24).reshape(2, 3, 4)
    np.testing.assert_allclose(sp.sech(x), 1 / np.cosh(np.asarray(x)), rtol=4e-15)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64"])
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
        ("float16", -800.0),
        ("bfloat16", 100.0),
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
        (jnp.asarray([1.0 + 1.0j, 2.0], dtype="complex128"), "complex128"),
        (jnp.asarray([2.0 + 0.0j], dtype="complex128"), "complex128"),
        (1.0 + 1.0j, "complex128"),
        (1.0 + 0.0j, "complex128"),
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


def test_naive_reciprocal_cosh_gradient_is_nan():
    """The defect `sech` exists to avoid, asserted against the naive form.

    A test of the *reason* for the function, which cannot rot: if JAX ever
    makes `1 / cosh` differentiate cleanly here, this fails and the docstring
    and registry row need revisiting.
    """
    naive = jax.grad(lambda x: 1 / jnp.cosh(x))
    assert jnp.isnan(naive(800.0))
    assert jnp.isnan(naive(jnp.float32(100.0)))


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


@pytest.mark.parametrize(
    "x",
    [1e-12, 1e-8, 1e-6, 1e-3, 0.1, 1.0, 5.0, 30.0, 300.0, 400.0, 700.0, 708.0, 709.0],
)
def test_gradient_keeps_its_relative_accuracy_float64(x):
    """The hand-written rule has no cancellation near zero.

    Differentiating the value form directly gives errors of about 2e-4 at 1e-12
    and 2e-10 at 1e-6; this holds the rule to 4e-15 everywhere. The measured
    worst case over the whole range is 1.1e-15, at |x| near 20.
    """
    sech_true, grad_true = _true(x)
    assert _rel(sp.sech(x), sech_true) < 4e-15
    assert _rel(jax.grad(sp.sech)(x), grad_true) < 4e-15
    assert _rel(jax.grad(sp.sech)(-x), -grad_true) < 4e-15


@pytest.mark.parametrize(
    "x", [1e-8, 1e-6, 1e-3, 0.1, 1.0, 5.0, 30.0, 80.0, 85.0, 87.0, 88.0]
)
def test_gradient_keeps_its_relative_accuracy_float32(x):
    """Measured worst case is 4.4e-7 over float32's whole range."""
    xj = jnp.asarray(x, dtype=jnp.float32)
    sech_true, grad_true = _true(xj)
    assert _rel(sp.sech(xj), sech_true) < 1e-6
    assert _rel(jax.grad(sp.sech)(xj), grad_true) < 1e-6
    assert _rel(jax.grad(sp.sech)(-xj), -grad_true) < 1e-6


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


@pytest.mark.parametrize("wrap", [lambda f: f, jax.jit], ids=["eager", "jit"])
@pytest.mark.parametrize("dtype", list(_GRIDS))
def test_value_and_gradient_over_the_whole_range(dtype, wrap):
    """A dense grid, both signs, so an error confined to a sub-range cannot hide.

    Run eagerly and under `jax.jit`, since a regression can exist only while
    tracing, where XLA also decides what to flush.
    """
    lo, hi, rtol = _GRIDS[dtype]
    tiny = float(jnp.finfo(dtype).tiny)
    pos = np.concatenate([np.geomspace(lo, 1.0, 40), np.linspace(1.0, hi, 300)])
    xj = jnp.asarray(np.concatenate([pos, -pos]), dtype=dtype)
    value = wrap(sp.sech)(xj)
    grad = wrap(jax.vmap(jax.grad(sp.sech)))(xj)
    for xi, v, g in zip(xj, value, grad, strict=True):
        sech_true, grad_true = _true(xi)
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


def test_forward_mode_matches_reverse():
    """`jvp` with a non-unit tangent agrees with `grad`.

    Reverse mode transposes away any term of the rule that does not depend on
    the tangent, so only forward mode can see one.
    """
    x = jnp.linspace(-30.0, 30.0, 61)
    t = jnp.linspace(0.5, 2.0, 61)
    _, tangent = jax.jvp(sp.sech, (x,), (t,))
    reverse = jax.vmap(jax.grad(sp.sech))(x) * t
    np.testing.assert_allclose(tangent, reverse, rtol=4e-15)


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


@pytest.mark.parametrize(
    ("dtype", "hi"),
    [("float64", 709.0), ("float32", 88.0), ("float16", 10.3), ("bfloat16", 87.0)],
)
def test_forward_mode_matches_reverse_whole_range(dtype, hi):
    """`jvp` and `grad` agree over each dtype's whole range, both signs.

    Reverse mode transposes away any term of the rule that does not depend on
    the tangent, so an error confined to forward mode in a sub-range needs this.
    """
    pos = np.concatenate([np.geomspace(1e-3, 1.0, 40), np.linspace(1.0, hi, 400)])
    x = jnp.asarray(np.concatenate([-pos, pos]), dtype=dtype)
    t = jnp.asarray(np.linspace(0.5, 2.0, x.size), dtype=dtype)
    primal, forward = jax.jvp(sp.sech, (x,), (t,))
    np.testing.assert_array_equal(primal, sp.sech(x))
    reverse = jax.vmap(jax.grad(sp.sech))(x) * t
    eps = float(jnp.finfo(dtype).eps)
    np.testing.assert_allclose(
        np.asarray(forward, float), np.asarray(reverse, float), rtol=4 * eps, atol=0
    )


@pytest.mark.parametrize("x", [10.5, 11.0])
def test_float16_gradient_in_the_subnormal_band(x):
    """The float16 result is a subnormal between 10.4 and 11.09, and so is its gradient.

    Compared absolutely, to the spacing of float16 subnormals (6e-8), in both
    reverse and forward mode.
    """
    xj = jnp.asarray(x, dtype="float16")
    _, grad_true = _true(xj)
    assert abs(float(jax.grad(sp.sech)(xj)) - float(grad_true)) < 2e-7
    _, tangent = jax.jvp(sp.sech, (xj,), (jnp.asarray(1.0, dtype="float16"),))
    assert abs(float(tangent) - float(grad_true)) < 2e-7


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


def test_jit_vmap_grad_agree():
    """The usual transforms compose and agree with the eager value."""
    x = jnp.linspace(-30.0, 30.0, 61)
    eager = sp.sech(x)
    np.testing.assert_allclose(jax.jit(sp.sech)(x), eager, rtol=4e-15)
    np.testing.assert_allclose(jax.vmap(sp.sech)(x), eager, rtol=4e-15)
    g = jax.vmap(jax.grad(sp.sech))(x)
    np.testing.assert_allclose(g, -eager * np.tanh(np.asarray(x)), rtol=4e-15)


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
