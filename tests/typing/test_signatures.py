"""Static-typing guard for the public API.

This fixture is the *only* thing pyright, ty and mypy are pointed at (see
``[tool.pyright]``, ``[tool.ty.src]`` and ``[tool.mypy]`` in ``pyproject.toml``).
It exists so the public signatures cannot silently regress, without asking the
whole -- not yet checker-clean -- source tree to pass. Widen the scoping in
``pyproject.toml`` as more of the tree becomes clean.

Every binding below is annotated explicitly: the assignment is the assertion.
If a public function's parameter or return type drifts, one of these fails to
type check under `mypy --strict`, pyright and ty, even though the runtime
assertions are trivial.
"""

from typing import TypeAlias

import jax.numpy as jnp
from jaxtyping import Array

import spexial as sp

# Everything public returns a `jax.Array`, never a Python scalar.
Out: TypeAlias = Array


def test_version_is_a_string() -> None:
    """`spexial.__version__` is typed as `str`."""
    version: str = sp.__version__
    assert isinstance(version, str)


def test_comb_signature() -> None:
    """`comb(N, k, /)` takes two array-likes positionally and returns an Array."""
    from_scalars: Out = sp.comb(5, 2)
    from_floats: Out = sp.comb(5.5, 2.0)
    from_arrays: Out = sp.comb(jnp.asarray([5, 6]), jnp.asarray([2, 3]))
    assert from_scalars.shape == ()
    assert from_floats.shape == ()
    assert from_arrays.shape == (2,)


def test_gamma_signature() -> None:
    """`gamma(x, /)` takes one real array-like and returns an Array."""
    from_scalar: Out = sp.gamma(5.0)
    from_array: Out = sp.gamma(jnp.asarray([1.0, 2.0]))
    assert from_scalar.shape == ()
    assert from_array.shape == (2,)


def test_bessel_signatures() -> None:
    """`k0`/`k1`/`k2` each take one real array-like and return an Array."""
    k0: Out = sp.k0(1.0)
    k1: Out = sp.k1(jnp.asarray([1.0, 2.0]))
    k2: Out = sp.k2(1.0)
    assert k0.shape == ()
    assert k1.shape == (2,)
    assert k2.shape == ()


def test_zeta_signature() -> None:
    """`zeta(n, /)` takes one real array-like and returns an Array."""
    from_scalar: Out = sp.zeta(2.0)
    from_array: Out = sp.zeta(jnp.asarray([2.0, 3.0]))
    assert from_scalar.shape == ()
    assert from_array.shape == (2,)


def test_sech_signature() -> None:
    """`sech(x, /)` takes one array-like and returns an Array."""
    from_scalar: Out = sp.sech(0.5)
    from_array: Out = sp.sech(jnp.asarray([0.5, 1.0]))
    assert from_scalar.shape == ()
    assert from_array.shape == (2,)


def test_gammaincinv_signatures() -> None:
    """`gammaincinv(a, y, /)` and `gammainccinv(a, y, /)` take two array-likes."""
    from_scalars: Out = sp.gammaincinv(2.0, 0.5)
    from_arrays: Out = sp.gammainccinv(jnp.asarray([2.0, 3.0]), jnp.asarray([0.5, 0.1]))
    assert from_scalars.shape == ()
    assert from_arrays.shape == (2,)


def test_polylog_signature() -> None:
    """`polylog(n, z, /)` takes a static `int` order and an array-like `z`."""
    order: int = 2
    from_scalar: Out = sp.polylog(order, 0.25)
    from_array: Out = sp.polylog(order, jnp.asarray([0.25, 0.5]))
    assert from_scalar.shape == ()
    assert from_array.shape == (2,)


def test_incomplete_beta_signature() -> None:
    """`incomplete_beta(a, b, z, /, *, one_minus_z=None)` returns an Array."""
    from_scalars: Out = sp.incomplete_beta(2.0, 1.5, 0.5)
    from_array: Out = sp.incomplete_beta(2.0, 1.5, jnp.asarray([0.1, 0.5]))
    with_complement: Out = sp.incomplete_beta(
        2.0, 1.5, jnp.asarray([0.1, 0.5]), one_minus_z=0.5
    )
    assert from_scalars.shape == ()
    assert from_array.shape == (2,)
    assert with_complement.shape == (2,)


def test_gegenbauer_signatures() -> None:
    """`eval_gegenbauer(n, alpha, x, /)` and the plural form."""
    order: int = 3
    single: Out = sp.eval_gegenbauer(order, 1.0, 0.5)
    batched: Out = sp.eval_gegenbauer(order, 1.0, jnp.asarray([0.1, 0.2]))
    ladder: Out = sp.eval_gegenbauers(order, 1.0, 0.5)
    table: Out = sp.eval_gegenbauers(
        order, jnp.asarray([1.0, 2.0])[:, None], jnp.asarray([0.1, 0.2, 0.3])
    )
    assert single.shape == ()
    assert batched.shape == (2,)
    assert ladder.shape == (order + 1,)
    assert table.shape == (order + 1, 2, 3)


def test_sph_legendre_p_signature() -> None:
    """`sph_legendre_p(n, m, theta, /)` takes static `int`s and returns an Array."""
    degree: int = 2
    order: int = 1
    from_scalar: Out = sp.sph_legendre_p(degree, order, 0.5)
    from_array: Out = sp.sph_legendre_p(degree, order, jnp.asarray([0.5, 1.0]))
    assert from_scalar.shape == ()
    assert from_array.shape == (2,)


def test_sph_harm_y_signatures() -> None:
    """The three harmonic entry points, each returning a complex Array."""
    degree: int = 3
    order: int = 2
    spherical: Out = sp.sph_harm_y(degree, order, jnp.asarray([0.5, 1.0]), 0.25)
    uvec = jnp.asarray([0.0, 0.6, 0.8])
    cartesian: Out = sp.sph_harm_y_cart(degree, order, uvec)
    table: Out = sp.sph_harm_y_cart_all(degree, order, uvec)
    assert spherical.shape == (2,)
    assert cartesian.shape == ()
    assert table.shape == (degree + 1, 2 * order + 1)


def test_sph_harm_y_cart_all_terms_signature() -> None:
    """The unstacked table is a nested tuple of Arrays, not an Array."""
    degree: int = 3
    order: int = 2
    uvec = jnp.asarray([0.0, 0.6, 0.8])
    terms: tuple[tuple[Out, ...], ...] = sp.sph_harm_y_cart_all_terms(
        degree, order, uvec
    )
    assert len(terms) == degree + 1
    assert len(terms[0]) == 2 * order + 1
    assert terms[degree][order].shape == ()


def test_spherical_jn_signatures() -> None:
    """`spherical_jn(n, z, derivative=False)` and the all-orders table form."""
    order: int = 4
    value: Out = sp.spherical_jn(order, 2.0)
    slope: Out = sp.spherical_jn(order, jnp.asarray([1.0, 2.0]), derivative=True)
    positional: Out = sp.spherical_jn(order, 2.0, True)  # noqa: FBT003 -- scipy's
    table: Out = sp.spherical_jn_all(order, jnp.asarray([1.0, 2.0]))
    table_slope: Out = sp.spherical_jn_all(order, 2.0, derivative=True)
    upward: Out = sp.spherical_jn(order, 2.0, recurrence=sp.SphericalJnRecurrence.UP)
    by_name: Out = sp.spherical_jn_all(order, 2.0, recurrence="down")
    assert value.shape == ()
    assert upward.shape == ()
    assert by_name.shape == (order + 1,)
    assert slope.shape == (2,)
    assert positional.shape == ()
    assert table.shape == (order + 1, 2)
    assert table_slope.shape == (order + 1,)
