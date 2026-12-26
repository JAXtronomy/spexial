"""Inverses of the regularized incomplete gamma functions."""

__all__ = ["gammainccinv", "gammaincinv"]

import functools as ft
from typing import Any, Final, TypeAlias

import jax
import jax.numpy as jnp
from jax import lax
from jax.custom_derivatives import SymbolicZero
from jax.scipy.special import gammainc, gammaincc, gammaln, ndtri, xlogy

from .custom_types import AnyArray, AnyArrayLike

_ITERATIONS: Final = 4
"""Halley steps after the starting value.

The starting value is within a few percent of the root over the whole domain,
and a Halley step cubes the error, so three steps reach machine precision in
float64 on every point of the measured grid (see *Accuracy and domains*). The
fourth is margin for the regions where the start is worst, a between 1 and 3.
"""

_MAX_STEP: Final = 2.0
"""Largest change of ``log x`` in one step, so a poor start cannot overshoot."""

_REFINE_UP_TO: Final = 1e7
"""Above this ``a`` the starting value is returned as it is.

Wilson and Hilferty's start is off by order ``a^(-3/2)`` there, which is
already below what `jax.scipy.special.gammainc` can resolve -- it differs from
scipy by ~1e-8 at ``a = 1e7``, so a step could only chase its own error -- and
at ``a ~ 1e300`` its series does not terminate in useful time.
"""


_State: TypeAlias = tuple[AnyArray, AnyArray, AnyArray, AnyArray]
"""The loop carry: ``(log x, a, s, in_upper_tail)``."""


def _tail(upper: bool, y: AnyArray, /) -> tuple[AnyArray, AnyArray]:  # noqa: FBT001
    """Pick the tail that is small, and its probability ``s``, from ``y``.

    ``P(a, x) = y`` is the same equation as ``Q(a, x) = 1 - y``. Whichever of
    ``P`` and ``Q`` is the smaller is the one to solve, because it is
    well conditioned in its own tail and ``1 - y`` is exact for ``y >= 1/2``.
    Returns ``(in_upper_tail, s)`` with ``s <= 1/2``: solve ``Q = s`` where
    ``in_upper_tail``, else ``P = s``.
    """
    in_upper = y <= 0.5 if upper else y > 0.5  # y is Q, or P
    return in_upper, jnp.where(in_upper == upper, y, 1 - y)


def _start(a: AnyArray, s: AnyArray, in_upper: AnyArray, /) -> AnyArray:
    """Start ``log x`` from one of three asymptotic forms, chosen by regime.

    - Small ``x``: ``P ~ x^a / Gamma(a + 1)``, so
      ``log x = (log P + lgamma(a + 1)) / a``. For the lower tail when ``a < 1``
      or the form below has failed; for the upper tail when ``a < 1`` and the
      root is below 0.3.
    - ``Q`` at large ``x``: ``Q ~ x^(a-1) e^-x / Gamma(a)``, solved for ``x`` by
      four fixed-point steps. For the upper tail when ``a < 1`` and the root is
      above 0.3.
    - Everything else: the Wilson and Hilferty cube-root normal approximation,
      which wants ``a`` of order 1 or more.
    """
    z = jnp.where(in_upper, -ndtri(s), ndtri(s))
    log_s = jnp.log(s)

    log_p = jnp.where(in_upper, jnp.log1p(-s), log_s)
    log_x_small = (log_p + gammaln(a + 1)) / a

    base = 1 - 1 / (9 * a) + z / (3 * jnp.sqrt(a))
    log_x_wh = 3 * jnp.log(jnp.maximum(base, 1e-3)) + jnp.log(a)

    big = -log_s - gammaln(a)
    x = jnp.maximum(big, 1.0)
    for _ in range(4):
        x = jnp.maximum(big + (a - 1) * jnp.log(x) + jnp.log1p((a - 1) / x), 1.0)

    small = jnp.where(
        in_upper, (log_x_small < jnp.log(0.3)) & (a < 1), (a < 1) | (base < 0.5)
    )
    use_tail = in_upper & ~small & (a < 1)
    return jnp.where(small, log_x_small, jnp.where(use_tail, jnp.log(x), log_x_wh))


def _halley(_: Any, state: _State, /) -> _State:
    """One Halley step on ``log F(a, e^t) - log s``, in ``t = log x``.

    Module level, with everything it needs in the carry, so that its jaxpr is
    cached and an eager call does not compile the loop again.
    """
    t, a, s, in_upper = state
    info = jnp.finfo(a.dtype)
    log_s = jnp.log(s)
    lgamma_a = gammaln(a)
    lgamma_a1 = gammaln(a + 1)
    sign = jnp.where(in_upper, 1.0, -1.0)
    big = a > _REFINE_UP_TO
    a_lib = jnp.where(big, 1.0, a)  # what the library is asked: never the impossible

    x = jnp.exp(t)
    tiny = x < info.eps
    safe_x = jnp.where(tiny, 1.0, x)
    tail = jnp.where(in_upper, gammaincc(a_lib, safe_x), gammainc(a_lib, safe_x))
    under = tail < info.tiny

    log_xf = (a - 1) * t - x - lgamma_a + t  # log(x f(x))
    p_lead = jnp.exp(a * t - lgamma_a1)  # P for small x
    log_p_lead = a * t - x - lgamma_a1 - jnp.log1p(-jnp.minimum(x / (a + 1), 0.99))
    log_q_lead = log_xf - jnp.log(jnp.maximum(x - a + 1, 1e-3))
    log_tail = jnp.where(
        in_upper,
        jnp.where(
            tiny,
            jnp.log1p(-jnp.minimum(p_lead, 1 - info.eps)),
            jnp.where(under, log_q_lead, jnp.log(jnp.where(under, 1.0, tail))),
        ),
        jnp.where(tiny | under, log_p_lead, jnp.log(jnp.where(under, 1.0, tail))),
    )

    r = jnp.exp(log_xf - log_tail)
    err = log_tail - log_s
    c = jnp.where(in_upper, a - x + r, a - x - r)
    denom = 1 + sign * err * c / (2 * r)  # Halley's correction to the Newton step
    denom = jnp.where(jnp.abs(denom - 1) < 0.9, denom, 1.0)  # else plain Newton
    dt = jnp.where(big, 0.0, sign * err / r / denom)
    return t + jnp.clip(dt, -_MAX_STEP, _MAX_STEP), a, s, in_upper


def _solve(a: AnyArray, s: AnyArray, in_upper: AnyArray, /) -> AnyArray:
    r"""Solve ``Q(a, x) = s`` (``in_upper``) or ``P(a, x) = s`` for ``x``.

    Halley's method on ``u(t) = log F(a, e^t)`` with ``F`` the tail, in the
    variable ``t = log x``, so ``x`` stays positive. In that variable ``u`` is
    concave for both tails, which is why a step from any side does not run away.
    With ``r = x f(x) / F`` and ``f`` the gamma density, ``u' = r`` and
    ``u'' = r (a - x - r)`` for ``P``; ``u' = -r`` and ``u'' = -r (a - x + r)``
    for ``Q``.

    Three leading-term forms replace ``log F`` where the library value cannot
    be used: ``x`` too small to be evaluated, a tail that has underflowed (a
    step from a start on the wrong side of the root can land there), and ``Q``
    for tiny ``a`` and ``x``, where ``1 - P`` is formed. None is in effect at a
    converged answer, except the first, which is accurate to ``eps`` there.
    """
    t, *_ = lax.fori_loop(
        0, _ITERATIONS, _halley, (_start(a, s, in_upper), a, s, in_upper)
    )
    return jnp.exp(t)


def _endpoints(upper: bool, a: AnyArray, y: AnyArray, x: AnyArray, /) -> AnyArray:  # noqa: FBT001
    """Overlay the domain, as `scipy.special` has it, on the solver's ``x``.

    ``a`` must be non-negative and not ``nan`` and ``y`` in ``[0, 1]``. The
    endpoints ``y = 0`` and ``y = 1`` are ``0`` and ``inf`` (swapped for ``Q``),
    for any such ``a`` including 0 and ``inf``, where scipy returns them too. In
    the interior, ``a`` outside ``(0, inf)`` is ``nan``.
    """
    low, high = (jnp.inf, 0.0) if upper else (0.0, jnp.inf)
    out = jnp.where(y == 0, low, jnp.where(y == 1, high, x))
    ok = (a > 0) & (a < jnp.inf)
    out = jnp.where(
        ok | ((a == 0) | (a == jnp.inf)) & ((y == 0) | (y == 1)), out, jnp.nan
    )
    return jnp.where((y >= 0) & (y <= 1) & (a >= 0), out, jnp.nan)


@ft.partial(jax.custom_jvp, nondiff_argnums=(0,))
def _inverse(upper: bool, a: AnyArray, y: AnyArray, /) -> AnyArray:  # noqa: FBT001
    """Solve ``P(a, x) = y``, or ``Q(a, x) = y`` for ``upper``, with the edges."""
    a, y = jnp.asarray(a), jnp.asarray(y)
    # Values the solver can run on at every lane, so a `nan` or an edge cannot
    # reach it; `_endpoints` puts the right answer back.
    interior = (a > 0) & (a < jnp.inf) & (y > 0) & (y < 1)
    safe_a = jnp.where(interior, a, 1.0)
    safe_y = jnp.where(interior, y, 0.5)
    in_upper, s = _tail(upper, safe_y)
    return _endpoints(upper, a, y, _solve(safe_a, s, in_upper))


@ft.partial(_inverse.defjvp, symbolic_zeros=True)
def _inverse_jvp(
    upper: bool,  # noqa: FBT001
    primals: tuple[AnyArray, AnyArray],
    tangents: tuple[AnyArray | SymbolicZero, AnyArray | SymbolicZero],
    /,
) -> tuple[AnyArray, AnyArray]:
    r"""Implicit differentiation of ``F(a, x) = y``.

    With :math:`f(x) = x^{a-1} e^{-x} / \Gamma(a)` the gamma density,
    :math:`\partial_x P = f` and :math:`\partial_x Q = -f`, so
    :math:`\mathrm{d}x/\mathrm{d}y = \pm 1/f(x)`. For :math:`a`, the root of
    :math:`P(a, x) = p` has :math:`\mathrm{d}x/\mathrm{d}a = -\partial_a P / f`
    for either function, since :math:`Q = 1 - P`.
    """
    a, y = primals
    a_dot, y_dot = tangents
    x = _inverse(upper, a, y)

    # 1 / f(x). At x = inf the density is 0 and its reciprocal inf, not nan.
    log_f = xlogy(a - 1, x) - x - gammaln(a)
    inv_f = jnp.exp(-jnp.where(x == jnp.inf, -jnp.inf, log_f))

    out = jnp.zeros_like(x)
    if not isinstance(y_dot, SymbolicZero):
        out = out + (-y_dot if upper else y_dot) * inv_f
    if not isinstance(a_dot, SymbolicZero):
        # ∂P/∂a at fixed x, from the tail that is the smaller, as `_tail` picks.
        in_upper, _ = _tail(upper, y)
        _, dq = jax.jvp(lambda aa: gammaincc(aa, x), (a,), (a_dot,))
        _, dp = jax.jvp(lambda aa: gammainc(aa, x), (a,), (a_dot,))
        out = out - jnp.where(in_upper, -dq, dp) * inv_f
    return x, out


def _promote(a: AnyArrayLike, y: AnyArrayLike, /) -> tuple[AnyArray, AnyArray, Any]:
    """Broadcast to one floating dtype, at least float32 inside; return the caller's."""
    a, y = jnp.asarray(a), jnp.asarray(y)
    dtype = jnp.result_type(a, y)
    if jnp.issubdtype(dtype, jnp.complexfloating):
        msg = f"gammaincinv is only implemented for real a and y, got dtype {dtype}"
        raise ValueError(msg)
    if not jnp.issubdtype(dtype, jnp.floating):
        dtype = jnp.result_type(float)  # integers and bools: the default float
    work = dtype if jnp.finfo(dtype).bits >= 32 else jnp.float32
    a, y = jnp.broadcast_arrays(a.astype(work), y.astype(work))
    return a, y, dtype


def gammaincinv(a: AnyArrayLike, y: AnyArrayLike, /) -> AnyArray:
    r"""Invert the regularized lower incomplete gamma function in its second argument.

    Returns :math:`x` such that :math:`P(a, x) = y`, where
    :math:`P(a, x) = \gamma(a, x)/\Gamma(a)` is `jax.scipy.special.gammainc`.
    Name, argument order, domain and edge cases follow `scipy.special.gammaincinv`.
    This is the quantile function of the gamma distribution with shape ``a`` and
    unit scale.

    The solver works on the smaller tail, ``y`` or ``1 - y``, so that
    :math:`1 - y` is exact for :math:`y \ge 1/2` and a tiny upper-tail
    probability is not lost: pass the upper-tail value to `gammainccinv`
    instead when it is the one you have. It starts from the small-:math:`x`
    series, the :math:`x \gg a` asymptotics of :math:`Q`, or the Wilson and
    Hilferty cube-root normal approximation, by regime
    (DiDonato and Morris, *ACM TOMS* 12, 377, 1986), then takes four Halley
    steps on :math:`\log P` as a function of :math:`\log x` with
    `jax.scipy.special.gammainc` and `gammaincc`. The step count is fixed, so
    it composes with `jax.jit`, `jax.vmap` and `jax.grad`. The derivatives come
    from implicit differentiation, :math:`\partial_y x = 1/f(x)` with
    :math:`f(x) = x^{a-1}e^{-x}/\Gamma(a)` the gamma density, and
    :math:`\partial_a x = -\partial_a P/f(x)`, through a `jax.custom_jvp`, and
    not through the iterations. See *Accuracy and domains* in the documentation
    for the measured errors.

    JAX has had `jax.scipy.special.gammaincinv` since 0.12.1, and it differentiates
    about 1.4x faster than this at 10,000 points; use it where your floor allows.
    This function is for the jax versions below that.

    Reference: https://dlmf.nist.gov/8.2 for the definitions and
    https://dlmf.nist.gov/8.2.i for the derivative.

    Parameters
    ----------
    a
        Shape, :math:`a > 0`. Broadcast against ``y``.
    y
        Probability, :math:`0 \le y \le 1`. Broadcast against ``a``.

    Returns
    -------
    Array
        The :math:`x \ge 0` with :math:`P(a, x) = y`. ``0`` at :math:`y = 0` and
        ``inf`` at :math:`y = 1`; ``nan`` if ``a`` is not positive, or ``y``
        is outside :math:`[0, 1]`, or either is ``nan``. An integer or bool
        argument gives the default float, and ``float16`` and ``bfloat16`` are
        computed in float32 and rounded back. A result below the smallest normal
        number is flushed to ``0``, and so is a ``y`` below it.

    Examples
    --------
    >>> import jax
    >>> import spexial as sp

    >>> round(float(sp.gammaincinv(1.0, 0.5)), 12)  # log 2
    0.69314718056

    It inverts `jax.scipy.special.gammainc`:

    >>> import jax.scipy.special as jss
    >>> float(jss.gammainc(3.0, sp.gammaincinv(3.0, 0.9)))
    0.9

    The derivative with respect to ``y`` is the reciprocal of the gamma density,
    here :math:`e^x` for ``a = 1``:

    >>> round(float(jax.grad(sp.gammaincinv, argnums=1)(1.0, 0.5)), 12)
    2.0

    """
    a, y, dtype = _promote(a, y)
    return _inverse(False, a, y).astype(dtype)  # noqa: FBT003


def gammainccinv(a: AnyArrayLike, y: AnyArrayLike, /) -> AnyArray:
    r"""Invert the regularized upper incomplete gamma function in its second argument.

    Returns :math:`x` such that :math:`Q(a, x) = y`, where
    :math:`Q(a, x) = \Gamma(a, x)/\Gamma(a) = 1 - P(a, x)` is
    `jax.scipy.special.gammaincc`. Name, argument order, domain and edge cases
    follow `scipy.special.gammainccinv`. It is `gammaincinv` for the upper tail,
    the survival-function inverse of the gamma distribution: a small ``y`` keeps
    all its digits where ``gammaincinv(a, 1 - y)`` would lose them to the
    subtraction. The method, the derivatives and the accuracy are those of
    `gammaincinv`, which see.

    Parameters
    ----------
    a
        Shape, :math:`a > 0`. Broadcast against ``y``.
    y
        Probability, :math:`0 \le y \le 1`. Broadcast against ``a``.

    Returns
    -------
    Array
        The :math:`x \ge 0` with :math:`Q(a, x) = y`. ``inf`` at :math:`y = 0`
        and ``0`` at :math:`y = 1`; ``nan`` if ``a`` is not positive, or ``y``
        is outside :math:`[0, 1]`, or either is ``nan``. Dtypes as for
        `gammaincinv`.

    Examples
    --------
    >>> import spexial as sp

    >>> round(float(sp.gammainccinv(1.0, 0.5)), 12)  # log 2
    0.69314718056

    A tail probability of :math:`10^{-300}` is resolved, where
    ``gammaincinv(1.0, 1 - 1e-300)`` is ``inf``:

    >>> round(float(sp.gammainccinv(1.0, 1e-300)), 6)
    690.775528

    """
    a, y, dtype = _promote(a, y)
    return _inverse(True, a, y).astype(dtype)  # noqa: FBT003
