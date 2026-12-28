r"""The incomplete beta function.

Note that this module is NOT public API; only the name re-exported from the
top-level `spexial` namespace is.

The *unregularized* incomplete beta function

.. math::

    B(a, b, z) = \int_0^z t^{a-1}(1-t)^{b-1}\,\mathrm{d}t

(DLMF 8.17.1). SciPy and JAX both provide only the **regularized** one,
:math:`I_z(a, b)`, under the name ``betainc``; the two differ by a factor of
the complete beta function :math:`B(a, b)`.

Why not just multiply
---------------------

Because ``beta(a, b) * betainc(a, b, z)`` is `nan` for every :math:`b \le 0`:
``betainc`` is `nan` for :math:`b < 0`, and at :math:`b = 0` the product is a
pole of :math:`B(a, b)` times a zero. The integral itself is finite there for
:math:`z < 1`, so the reconstruction loses a domain the function has no trouble
with --
and :math:`b \le 0` is not exotic, it is an ordinary slope in the double
power-law density profiles this was written for.

`jax.scipy.special.hyp2f1` *can* express it for any ``b`` (DLMF 8.17.7), but it
is a `jax.lax.while_loop` whose trip count depends on its data: under
`jax.vmap` every lane pays the worst lane's iteration count, and its derivative
runs a second such loop. What is here instead is fixed-length evaluation
throughout -- two geometrically convergent series, and continued fractions with
a fixed number of steps where the series cancel -- with an exact O(1)
derivative rule.

Contributed from `galax <https://github.com/GalacticDynamics/galax>`_, where it
was written for the Zhao (1996) family of density profiles (Eq. 43).

"""

__all__ = ["incomplete_beta"]

import functools as ft
import math
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.custom_derivatives import SymbolicZero

from .custom_types import AnyArray, AnyArrayLike, ScalarLike

_NTERMS = 64
"""Series length. Both series below converge like 2^-k, so this is ~1e-19.

Not worth trimming: over a in [0.2, 8], b in [-2.5, 6] and z up to 1 - 1e-8,
fewer terms cost accuracy at moderate `a`, to save a fraction of a loop that
`_UNROLL` already shortened.
"""

_UNROLL = 16
"""How far to unroll the series loops.

Unrolling several-fold makes the small-z series faster, by a factor of a few
over not unrolling, for a cost in compile time that a traced `a` or `b`
gradient pays as well. Full unrolling (64) buys little more for a much
longer compile, and a trace-time Python loop is no faster while compiling
worse.
"""

_NEAR = 0.5
"""Half-width of the band around ``b + m == 0`` handled apart in `_expand_from`.

At most one step ``m`` has ``|b + m| < 1/2``. Its term,
``(w0^s - w^s) / s``, cancels for small ``s``; it is evaluated once, after the
scan, in a form with no cancellation for any ``s`` or dtype. Every other step
has ``|s| >= 1/2``, where the direct quotient loses nothing worth counting.
A narrow band around ``s = 0`` with an expansion in ``s`` inside it leaves the
rest of ``|s| < ~0.1`` to the direct form, which loses digits there, most in
float32.
"""

_EXPRL_COEFFS = tuple(1.0 / math.factorial(k + 1) for k in reversed(range(18)))
"""Taylor coefficients of ``expm1(y) / y = sum_k y^k / (k+1)!``, highest first.

At ``|y| < 1/2`` the first omitted term is ``0.5^18 / 19! ~ 3e-23``. Python
floats, so Horner's rule keeps the argument's dtype and weak type. Shared by
`_expm1_over` and `_a_eq_1`.
"""


@jax.custom_jvp
def _expm1(x: AnyArray, /) -> AnyArray:
    """``expm1(x)``, differentiated as ``e^x``.

    JAX differentiates ``expm1(x)`` as ``expm1(x) + 1``, which is exactly 0 for
    ``x`` below about -37 and carries a rounding error of ``eps e^-x`` just
    above it, where the derivative is a small number that a mixed second
    derivative needs to the last digit.
    """
    return jnp.expm1(x)


_expm1.defjvps(lambda dx, _, x: jnp.exp(x) * dx)


def _expm1_over(y: AnyArray, /) -> AnyArray:
    """``expm1(y) / y``, 1 at ``y = 0``, with exact derivatives of every order there.

    By its Taylor series for ``|y| < 1/2`` (a polynomial, so autodiff is exact
    at 0), and by the quotient outside it, where nothing cancels.
    """
    small = jnp.abs(y) < 0.5
    y_small = jnp.where(small, y, 0.0)
    y_large = jnp.where(small, 1.0, y)
    series = _EXPRL_COEFFS[0]
    for c in _EXPRL_COEFFS[1:]:
        series = series * y_small + c
    return jnp.where(small, series, _expm1(y_large) / y_large)  # type: ignore[no-any-return]


def _small_z(a: ScalarLike, b: ScalarLike, z: AnyArrayLike, /) -> AnyArray:
    r"""$B(a, b, z)$ for $z \leq 1/2$, by the defining Taylor series.

    Expanding $(1-t)^{b-1}$ binomially and integrating term by term,

    .. math::

        B(a, b, z) = z^a \sum_{k=0}^\infty \frac{(1-b)_k}{k!\,(a+k)} z^k

    The terms fall off like $z^k \leq 2^{-k}$, hence the fixed term count.

    Summed into a `jax.lax.scan` carry: the terms are batched over `z`, so
    materializing them all at once would cost a ``(*batch, 64)`` temporary and
    make this memory- rather than flop-bound.

    `a`, `b` and `z` are closed over rather than carried. Threading them
    through the carry (or `xs`) instead measures the same to within noise and
    returns bit-identical values -- JAX turns a closed-over tracer into a
    constant of the scan's jaxpr, so there is nothing there to hoist.
    """

    def step(
        carry: tuple[AnyArray, AnyArray, ScalarLike], k: ScalarLike, /
    ) -> tuple[tuple[AnyArray, AnyArray, ScalarLike], None]:
        total, z_pow, coeff = carry  # coeff = (1-b)_k / k!
        total = total + coeff / (a + k) * z_pow
        return (total, z_pow * z, coeff * (k + 1.0 - b) / (k + 1.0)), None

    init = (jnp.zeros_like(z), jnp.ones_like(z), jnp.ones_like(a))
    (total, _, _), _ = jax.lax.scan(
        jax.checkpoint(step), init, jnp.arange(_NTERMS), unroll=_UNROLL
    )
    return z**a * total  # type: ignore[no-any-return]


def _large_z(a: ScalarLike, b: ScalarLike, w: AnyArray, /) -> AnyArray:
    r"""$B(a, b, z)$ for $z > 1/2$, by reflecting about $t = 1/2$.

    Substituting $t = 1-u$ and splitting the range at $u = 1/2$,

    .. math::

        B(a, b, z) = \int_{w}^{1} u^{b-1}(1-u)^{a-1} du
                   = B(a, b, 1/2) + \int_w^{1/2} u^{b-1}(1-u)^{a-1} du

    with $w = 1 - z$. Expanding $(1-u)^{a-1}$ binomially (legitimate since
    $u \leq 1/2$ on the remaining range) and integrating term by term,

    .. math::

        B(a, b, z) = B(a, b, 1/2)
            + \sum_{m=0}^\infty \frac{(1-a)_m}{m!}
              \frac{(1/2)^{b+m} - w^{b+m}}{b+m}

    where the $b + m \to 0$ term is $\ln(1/(2w))$. Both pieces converge like
    $2^{-m}$.

    This branch is what makes $b \leq 0$ work: it never forms the complete beta
    function $B(a, b)$, which is what diverges there, while keeping the genuine
    $z \to 1$ divergence of $B(a, b, z)$ itself exact (as $w^b$, or $-\ln w$
    when $b = 0$).

    Summed into a `jax.lax.scan` carry, for the same reason as `_small_z`.

    The terms are summed by `_expand_from`, which also handles the one term with
    $b + m$ near zero, where the direct form cancels.

    Takes $w$ rather than $z$, so that a caller's own $1 - z$ goes straight in.
    """
    # `_small_z(a, b, 1/2)` below looks like a scalar being recomputed per
    # point. With a traced `a` and `b` computing it once and broadcasting is
    # no faster; with concrete ones it reads less memory, but a scalar built
    # with an explicit dtype is strongly typed, which would change the weak type
    # of the output for a Python-float `z`. So it takes `w`'s dtype and weak type.
    tail = _expand_from(a, b, w, 0.5, wide_b=False)
    return _small_z(a, b, jnp.full_like(w, 0.5)) + tail  # type: ignore[no-any-return]


def _expand_from(
    a: ScalarLike, b: ScalarLike, w: AnyArray, w0: AnyArrayLike, /, *, wide_b: bool
) -> AnyArray:
    r"""$\int_w^{w_0} u^{b-1}(1-u)^{a-1}\,du$, expanding $(1-u)^{a-1}$ binomially.

    .. math::

        \sum_{m=0}^\infty \frac{(1-a)_m}{m!} \frac{w_0^{b+m} - w^{b+m}}{b+m}

    with the :math:`b + m \to 0` term :math:`\ln(w_0 / w)`. The terms fall off
    like :math:`((a - 1) w_0)^m / m!`, so this is the piece of `_large_z` above
    :math:`z = 1/2` (:math:`w_0 = 1/2`), and of `_large_a` above its split
    (:math:`w_0 = 2/(a+2)`, where :math:`(a-1) w_0 < 2` however large ``a``).

    Each term is :math:`(w_0^s - w^s)/s` with :math:`s = b + m`. That cancels as
    :math:`s \to 0`; at most one step has :math:`|s| <` `_NEAR`, and it is
    evaluated once, after the scan, as

    .. math::

        \frac{w_0^s - w^s}{s} = w^s\,\Delta\,
            \frac{\operatorname{expm1}(s\Delta)}{s\Delta},
        \qquad \Delta = \ln(w_0 / w),

    which cancels for no :math:`s` and in no dtype; `_expm1_over` is a
    polynomial near 0, so every :math:`b`-derivative is exact at :math:`s = 0`,
    which integer slopes do hit (e.g. :math:`\gamma = 2` in Zhao's Eq. 7).
    Past :math:`|s\Delta| = 1/2` it is :math:`-w_0^s \operatorname{expm1}(-s\Delta)/s`
    instead: the product form's :math:`w`-derivative is a difference of two terms
    that cancel to :math:`w^{s-1}` as :math:`w \to 0`, which a mixed
    :math:`b`-then-:math:`w` derivative inherits.

    The sum is carried divided by a scale and multiplied back at the end. For
    `_large_z` (:math:`-5 \le b \le 10`, :math:`w_0 = 1/2`, in float32 or
    float64, since `_half_up` upcasts half precision) the scale is the scalar
    :math:`w_0^b`. With ``wide_b`` (`_split_at`, for `_large_a` and
    `_negative_b`, where :math:`b` is unbounded below) it is per point, the
    larger of :math:`w_0^b` and :math:`w^b`, so that every term is at most 1 and
    the sum, about :math:`1/|b|`, can neither overflow nor sink to the bottom of
    the float range; the scale is then applied through `_exp_of_log_term`, whose
    reverse mode stays finite up to the top of the float range. (Scaled by
    :math:`w_0^b` alone, :math:`(w/w_0)^b` overflowed inside the sum for very
    negative :math:`b`: ``inf`` and ``nan`` gradients, in forward mode too, from
    values of about :math:`10^{297}`.)

    At :math:`w = 0` (:math:`z = 1`) there is nothing to cancel -- :math:`w^s`
    is 0 for :math:`s > 0` -- so the skipped term there is
    :math:`w_0^s / s`; :math:`s \le 0` at :math:`w = 0` is the pole, which the
    callers handle. :math:`\ln w` is taken of a safe value there, so that no
    :math:`-\infty` sits under the mask.

    Summed into a `jax.lax.scan` carry: the terms are batched over ``w``, so
    materializing them all at once would make this memory- rather than
    flop-bound.
    """
    if wide_b:
        parts = ft.partial(_expand_parts, per_point=True)
        return _exp_of_log_term(parts, a, b, (w, w0))
    log_scale, scaled = _expand_parts(a, b, (w, w0), per_point=False)
    # w0^b = 2^-b for b >= -5: nowhere near overflow.
    return scaled * jnp.exp(log_scale)  # type: ignore[no-any-return]


def _expand_parts(
    a: AnyArrayLike,
    b: AnyArrayLike,
    xs: tuple[AnyArray, AnyArrayLike],
    /,
    *,
    per_point: bool,
) -> tuple[AnyArray, AnyArray]:
    """`_expand_from`'s sum and the log of its scale: the value is ``sum * e^log``."""
    w, w0 = xs
    # An array, weakly typed for a Python scalar: Python float arithmetic on a
    # concrete `b` (0.5 ** -1100) would raise `OverflowError`, not return inf.
    w0 = jnp.asarray(w0)
    log_w0 = jnp.log(w0)
    at_0 = w == 0
    # log w of a safe value at w = 0, so that no -inf sits under the masks.
    delta = log_w0 - jnp.log(jnp.where(at_0, w0, w))  # log(w0 / w) >= 0
    log_r_b = -b * delta  # log (w / w0)^b
    # Each term w0^(b+m) - w^(b+m) is scale * (A w0^m - B w^m), with
    # A = w0^b / scale and B = w^b / scale; 0^b = 0 for b > 0 at w = 0.
    if per_point:
        # The larger of w0^b and w^b, so that A, B <= 1. The choice cancels out
        # of the value and of every derivative, so the tie at w = w0 or b = 0
        # does not matter.
        up = jnp.maximum(log_r_b, 0.0)
        log_scale = b * log_w0 + up
        w0_factor: AnyArrayLike = jnp.exp(-up)
        w_start = jnp.where(at_0, 0.0, jnp.exp(log_r_b - up))
    else:
        log_scale = b * log_w0
        w0_factor = 1.0
        w_start = jnp.where(at_0, 0.0, jnp.exp(log_r_b))

    # Each term is w0^m (A - rho_m) coeff_m / s with coeff_m = (1-a)_m / m! and
    # rho_m = w_m / w0_m = (w / w0)^m times its start, so the scan carries
    # c_m = coeff_m w0^m and rho_m: both stay O(1) however large `a` is (|c_m|
    # stays below about 6 over the `_NTERMS` steps for `_large_z`'s w0 = 1/2 at
    # a <= 8.5 and below 2 for `_large_a`'s w0), where coeff_m alone, about
    # a^m / m!, overflows past a ~ 2e6 (and past 100 in float32).
    #
    # The one step with |s| < `_NEAR` is skipped here and added afterwards; the
    # scan only records its c_m and `s` (scalars). Everything but `total` and
    # `rho_m` is a scalar (and `w0_factor`, per point), so a step costs each
    # point a subtraction, a division by a scalar, a multiply-add and a
    # multiply.
    Carry = tuple[AnyArrayLike, ...]
    ratio = w / w0  # <= 1 above the hand-over, 0 at w = 0

    def step(carry: Carry, m: ScalarLike, /) -> tuple[Carry, None]:
        total, rho_m, c_m, near_c, near_s = carry
        s = b + m
        in_band = jnp.abs(s) < _NEAR
        # Divided per point, not folded into one scalar c / s: folded, reverse
        # mode forms the cotangent ct * (A - rho_m) before the 1 / s^2 that
        # tames it, and the b- and a-gradients lose about 1e-13 relative where
        # the value nears 1e307, against about 1e-14 divided per point.
        in_c = jnp.where(in_band, 0.0, c_m)
        total = total + in_c * ((w0_factor - rho_m) / jnp.where(in_band, 1.0, s))
        near_c = jnp.where(in_band, c_m, near_c)
        near_s = jnp.where(in_band, s, near_s)
        next_c = c_m * (m + 1.0 - a) / (m + 1.0) * w0
        carry = (total, rho_m * ratio, next_c, near_c, near_s)
        return carry, None

    zero = jnp.zeros_like(log_w0 * b)  # floating, weakly typed if both are
    init = (jnp.zeros_like(w), w_start, jnp.ones_like(a * w0), zero, zero)
    (total, _, _, near_c, near_s), _ = jax.lax.scan(
        step, init, jnp.arange(_NTERMS), unroll=_UNROLL
    )
    # The skipped step, relative to w0^b: with y = -s delta and c_m its
    # coefficient times w0^m, (w0^s - w^s) / s / w0^b = c_m (1 - e^y) / s
    # = c_m delta expm1(y) / y for |y| < 1/2, and c_m (-expm1(y)) / s past it,
    # where the first form's w-derivative cancels two terms of size
    # 1 / (w |y|) down to e^y / w (a mixed b-then-w derivative lost up to
    # (w0 / w)^s eps / (s delta) relative). At w = 0 there is nothing to
    # cancel -- w^s = 0 for s > 0 -- so it is c_m / s, a scalar (s <= 0 at
    # w = 0 is the pole, which the callers handle; `s` is guarded only to keep
    # `nan` out of the mask). The scale there is w0^b, since w^b = 0.
    y = -near_s * delta
    small_y = jnp.abs(y) < 0.5
    skipped = jnp.where(
        small_y,
        delta * _expm1_over(jnp.where(small_y, y, 0.0)),
        -_expm1(jnp.where(small_y, -1.0, y)) / jnp.where(small_y, 1.0, near_s),
    )
    near = w0_factor * near_c * skipped
    # Divided only where used: elsewhere a tiny `s` (|b| < 1.5e-154) overflows
    # this quotient's derivative, and the `where` turns its zero cotangent into
    # `0 * inf = nan` in the b-gradient.
    near_at_0 = near_c / jnp.where(at_0 & (near_s > 0), near_s, 1.0)
    return log_scale, total + jnp.where(at_0, near_at_0, near)


_CF_FROM = 10.0
r"""Above this ``b``, `_large_b` replaces the two series.

Both series expand :math:`(1-t)^{b-1}` binomially, and its coefficients
:math:`(1-b)_k / k!` alternate and grow like :math:`b^k / k!`: at
:math:`z = 1/2` the sum is a near-total cancellation. Over :math:`a \le 8` the
series is still accurate at :math:`b = 10`
(`test_continuous_across_the_switches` holds it to the continued fraction
there at rtol :math:`10^{-13}`), and loses digits steadily above that. The
continued fraction is accurate from :math:`b = 0.1` up
(tested to rtol :math:`10^{-12}` from :math:`b = 0.1` at large ``a`` in
`test_large_a_matches_mpmath`, and above :math:`b = 10` in
`test_large_b_matches_mpmath`), so the switch can sit wherever the series is
still accurate.
"""

_CF_STEPS = 64
r"""Double steps of the continued fraction (each an even and an odd term).

The slowest case is the reflected fraction -- large first parameter -- just
above its switch point, at small ``a``: at :math:`a = 0.1, b = 10^3` it is
still short of rounding at 32 and 48 steps; at 64
it is within the :math:`2\times10^{-14}` that
`test_continued_fraction_converged_near_x0` asserts, and more steps change
nothing. What remains is rounding, growing like :math:`b\,\epsilon`: tested to
rtol :math:`10^{-11}` out to :math:`b = 10^4` (`test_large_b_matches_mpmath`)
and :math:`10^{-12}` at :math:`a = 0.1` out to :math:`10^5`
(`test_large_b_small_a`).
"""


def _continued_fraction(
    a: AnyArrayLike, b: AnyArrayLike, x: AnyArray, /, steps: int = _CF_STEPS
) -> AnyArray:
    r"""Evaluate the DLMF 8.17.22 continued fraction by the modified Lentz method.

    .. math::

        B(a, b, x) = \frac{x^a (1-x)^b}{a} \cdot
            \cfrac{1}{1 + \cfrac{d_1}{1 + \cfrac{d_2}{1 + \cdots}}}

    with :math:`d_{2m+1} = -\frac{(a+m)(a+b+m)x}{(a+2m)(a+2m+1)}` and
    :math:`d_{2m} = \frac{m(b-m)x}{(a+2m-1)(a+2m)}`. Returns the fraction,
    :math:`1/(1 + d_1/(1 + \cdots))`. It converges fast for
    :math:`x < (a+1)/(a+b+2)`, and its terms are bounded for any :math:`b > 0`,
    so -- unlike the series -- nothing cancels as :math:`b` grows. A fixed
    number of steps, as for the series, so `vmap` lanes do not wait on each
    other.
    """
    # Lentz's guard against a zero denominator: the dtype's smallest normal, as
    # a Python float so that it does not promote the carry.
    tiny = float(jnp.finfo(x.dtype).tiny)
    guard = lambda v: jnp.where(jnp.abs(v) < tiny, tiny, v)  # noqa: E731

    def step(
        carry: tuple[AnyArray, AnyArray, AnyArray], m: ScalarLike, /
    ) -> tuple[tuple[AnyArray, AnyArray, AnyArray], None]:
        c, d, h = carry
        even = m * (b - m) * x / ((a + 2.0 * m - 1.0) * (a + 2.0 * m))
        odd = -(a + m) * (a + b + m) * x / ((a + 2.0 * m) * (a + 2.0 * m + 1.0))
        for coeff in (even, odd):
            d = 1.0 / guard(1.0 + coeff * d)
            c = guard(1.0 + coeff / c)
            h = h * d * c
        return (c, d, h), None

    d = 1.0 / guard(1.0 - (a + b) * x / (a + 1.0))
    init = (jnp.ones_like(x), d, d)
    # Not unrolled, unlike the series: a traced ``a`` or ``b`` goes through a
    # `lax.switch`, which compiles every branch, so this is compiled whenever
    # either is traced. Unrolled 16-fold it made a second ``b``-derivative
    # compile far more slowly, for no runtime gain.
    (_, _, h), _ = jax.lax.scan(jax.checkpoint(step), init, jnp.arange(1, steps + 1))
    return h  # type: ignore[no-any-return]


def _complete_beta(a: ScalarLike, b: ScalarLike, /) -> AnyArray:
    r"""$\log B(a, b)$ for $a, b > 0$, as the two fractions at the switch point.

    :math:`B(a, b) = B(a, b, x_0) + B(b, a, 1 - x_0)`, two positive terms, so no
    cancellation. Not ``betaln``: `jax.scipy.special.betaln` is only good to
    :math:`3\times10^{-7}` at :math:`(a, b) = (8, 10)`. Returned as a logarithm,
    so that a complete beta function far below the smallest normal number --
    :math:`B(301, 1000) \approx 4\times10^{-307}` -- does not round to zero before
    it is used. Computed once per call, not per point, so `vmap` over ``z`` does
    not repeat it.
    """
    x0 = (a + 1.0) / (a + b + 2.0)
    # The front factor x^a (1-x)^b is the same for both terms, and is formed from
    # x0 itself, by `_log1m`, not `log` of a rounded `1 - x0` scaled by b.
    log_front = a * jnp.log(x0) + b * _log1m(jnp.asarray(x0))
    h = _continued_fraction(
        jnp.stack([a, b]),
        jnp.stack([b, a]),
        jnp.stack([x0, 1.0 - x0]),
    )
    return log_front + jnp.log(h[0] / a + h[1] / b)  # type: ignore[no-any-return]


def _large_b(
    a: ScalarLike, b: ScalarLike, z: AnyArray, w: AnyArray | None, /
) -> AnyArray:
    r"""$B(a, b, z)$ for $b > 0$, by the continued fraction and reflection.

    Below the switch point :math:`x_0 = (a+1)/(a+b+2)` the fraction converges
    as it stands; above it, by the reflection
    :math:`B(a, b, z) = B(a, b) - B(b, a, 1-z)`, where it converges for the
    swapped arguments. One fraction per point, with the arguments swapped where
    reflected; the complete :math:`B(a, b)` comes from `_complete_beta`.

    Known limit: where the value is tiny (near the bottom of the float range, and
    from far larger values in float32), the reverse-mode :math:`a`- and
    :math:`b`-gradients lose several digits (the value and forward mode do not),
    most likely to subnormal intermediates in the transposed recurrence. It is
    documented, not fixed.

    Each term is :math:`\exp(\log(\text{front}) + \log(h / p))`, with
    :math:`p` the fraction's first parameter: the front factor
    :math:`z^a (1-z)^b` is the same either way round and is formed from ``z``
    by `_log1m` (or from the caller's ``w`` by `_logs`), never from a rounded
    ``1 - z`` scaled by ``b``, nor from XLA's ``log1p`` where it is
    inaccurate; and the fraction is folded
    into the exponent, so a front factor below the smallest normal number does
    not flush to zero while the term itself is representable.
    """
    x0 = (a + 1.0) / (a + b + 2.0)
    swap = z >= x0
    # z = 0 and z = 1 make the term exactly zero (the direct one at 0, the
    # reflected one at 1). Evaluated, `log(0)` would put `0 * -inf` into the
    # a- and b-derivatives; it is a genuine zero for every a, b > 0, so its
    # parameter derivatives are zero too. The substitute is on the side the
    # endpoint takes, where that fraction converges: a fixed 1/2 ran the direct
    # fraction far above x0 at large b, where it went negative (-27.9 at
    # (2, 1000)), and its `log` made the masked gradients `nan`.
    endpoint = (z == 0) | _is_one(z, w)
    # Constant: a derivative through `x0` makes `-a/z^2 * 0` a nan at tiny z
    # under a reverse-mode outer pass.
    fill = jax.lax.stop_gradient(jnp.where(z == 0, 0.5 * x0, 0.5 * (1.0 + x0)))
    zs = jnp.where(endpoint, fill, z)
    ws = 1.0 - zs if w is None else jnp.where(endpoint, 1.0 - fill, w)
    log_z, log_w = _logs(zs, None if w is None else ws)
    log_front = a * log_z + b * log_w
    # In z's dtype: a weak float64 per-lane array would run the whole recurrence
    # in float64 for a float32 z under x64.
    first = jnp.where(swap, b, a).astype(z.dtype)
    second = jnp.where(swap, a, b).astype(z.dtype)
    h = _continued_fraction(first, second, jnp.where(swap, ws, zs))
    log_term = log_front + jnp.log(h / first)
    term = jnp.where(endpoint, 0.0, jnp.exp(log_term))
    # B(a, b) - term, as B(a, b) (1 - term / B(a, b)) with the ratio from the
    # logarithms: near the bottom of the float range the term alone is
    # subnormal, which XLA flushes to 0, and B(301, 1000, 0.255) came back as
    # B(301, 1000), 2.4% high. The endpoint's term is a genuine 0.
    log_complete = _complete_beta(a, b)
    ratio = jnp.where(endpoint, -jnp.inf, log_term - log_complete)
    reflected = -jnp.exp(log_complete) * _expm1(ratio)
    out = jnp.where(swap, reflected, term)
    # Past b ~ (a + 1)/eps the switch point x0 is below eps, `1 - x0` rounds to 1,
    # and the reflected fraction's first denominator is exactly zero. Long before
    # that the b*eps rounding has taken every digit (all of them by b ~ 1e15),
    # so say so with `nan` rather than return a confident `inf` or `0`.
    # Judged against z's eps, not float64's: a float64 x0 from Python-float a
    # and b let float32 past 1/eps32 through
    # (`test_large_b_past_one_over_eps_in_float32`).
    too_large = x0 < jnp.finfo(z.dtype).eps
    return jnp.where(too_large, jnp.nan, out)  # type: ignore[no-any-return]


def _series(
    a: ScalarLike, b: ScalarLike, z: AnyArray, w: AnyArray | None, /
) -> AnyArray:
    """$B(a, b, z)$ by `_small_z` and `_large_z`, switched at $z = 1/2$."""
    # For b <= 0 the integral diverges at z = 1, a genuine pole (GH-67), and is
    # returned as inf directly.
    pole = _is_one(z, w) & (b <= 0)
    # Both branches are evaluated, so clamp each one's input to the range where
    # it is well behaved; `where` then discards the unused value. Clamped by
    # `where`, not `minimum`/`maximum`: those split the derivative at a tie,
    # and at exactly z = 1/2 the series' z-derivative came out halved.
    lower = z <= 0.5
    if w is None:
        w_up = 1.0 - z
    else:
        # A caller's `w` can be small enough for (2w)^b, the first term of
        # `_large_z`'s sum, to overflow at b < 0, giving `inf - inf` there. The
        # value is at least about 1.9 (2w)^b, so it is `inf` wherever (2w)^b
        # is within e^-0.5 of the float maximum: those lanes return `inf`, and
        # `_large_z` takes a harmless `w`. The margin covers the sum's own
        # rounding of (2w)^b, which overflowed an ulp before this test did.
        log_max = math.log(float(jnp.finfo(w.dtype).max))
        over = jax.lax.stop_gradient(b * jnp.log(2.0 * w)) > log_max - 0.5
        pole = pole | over
        w_up = jnp.where(over, 0.5, w)
    value = jnp.where(
        lower,
        _small_z(a, b, jnp.where(lower, z, 0.5)),
        _large_z(a, b, jnp.where(lower, 0.5, w_up)),
    )
    if w is not None:
        # Past the float range the tangent is 0, as in `_split_at`.
        value = jnp.where(jnp.isinf(value), jax.lax.stop_gradient(value), value)
    return jnp.where(pole, jnp.inf, value)  # type: ignore[no-any-return]


_CF_A_FROM = 8.0
r"""Above this ``a``, the series give way to `_large_b` or `_large_a`.

`_large_z` expands :math:`(1-u)^{a-1}` over :math:`u \in [w, 1/2]`, and its
coefficients :math:`(1-a)_m/m!` cancel just as :math:`(1-b)_k/k!` do for
large :math:`b`. Over :math:`b \in [-5, 10]`, the series' range below the
switch, its worst error sits just above the :math:`z = 1/2` seam: it
holds :math:`10^{-11}` at :math:`a = 8` and loses digits steadily above that.
(Below :math:`b = -5` it is `_negative_b`'s range: there the series also loses
digits steadily as :math:`b` falls.)
"""

_CF_A_B_MIN = 0.1
r"""For large ``a``: at or above this ``b``, `_large_b`; below it, `_large_a`.

`_large_b`'s reflection subtracts from the complete :math:`B(a, b) \sim 1/b`,
so it loses about :math:`\log_{10}(1/b)` digits as :math:`b \to 0^+`, and has
no meaning at :math:`b \le 0`, where :math:`B(a, b)` diverges. From 0.1 it is
tested to rtol :math:`10^{-12}` up to :math:`a = 50`
(`test_large_a_matches_mpmath`); below it `_large_a`, which needs no
reflection, takes over.
"""


def _large_a(
    a: ScalarLike, b: ScalarLike, z: AnyArray, w: AnyArray | None, /
) -> AnyArray:
    r"""$B(a, b, z)$ for large $a$ and $b < $ `_CF_A_B_MIN`, including $b \le 0$.

    Split at :math:`s = a/(a+2)`. Below it, the continued fraction directly:
    that is at or below its switch point :math:`x_0 = (a+1)/(a+b+2)` whenever
    :math:`b \le 1 + 2/a` -- so for every :math:`b < 0.1` routed here -- and
    beyond :math:`x_0` it still converges in this range, only more slowly
    (checked against mpmath; for :math:`-(a+2) < b \le -1`, :math:`x_0 > 1`,
    and below that :math:`x_0 < 0`, where the textbook criterion says
    nothing). Above it,

    .. math::

        B(a, b, z) = B(a, b, s) + \int_{1-z}^{2/(a+2)} u^{b-1}(1-u)^{a-1}\,du,

    the second term by `_expand_from` with :math:`w_0 = 2/(a+2)`. That is the
    expansion `_large_z` uses from :math:`w_0 = 1/2`, where its terms grow like
    :math:`(a/2)^m/m!` and cancel; here they fall like :math:`2^m/m!`
    (:math:`(a-1) w_0 < 2`), costing under a digit. Tested against mpmath to
    rtol :math:`5\times10^{-13}` over :math:`a \in [12, 100]`,
    :math:`b \in [-50, 0.1)` and :math:`z` to :math:`1 - 10^{-12}`
    (`test_large_a_small_b`), and to :math:`2\times10^{-13}` just above the
    split for :math:`b` down to -381.57 (`test_large_a_just_above_the_split`),
    where the series loses its digits.

    At :math:`z = 1` with :math:`b \le 0` the integral diverges: the pole is
    returned as ``inf``. At :math:`z = 0` the term is a genuine zero, guarded as
    in `_large_b`.
    """
    # Arrays, weakly typed when ``a`` is a Python scalar, so `z` sets the dtype.
    # The result does not depend on where the split sits, so it carries no
    # a-derivative: differentiated, the two pieces' derivatives through it cancel
    # at the size of the value, leaving a visible relative error in d/da near
    # z = 1 (at (21.16, -5, 1 - 1e-12)).
    split = jax.lax.stop_gradient(jnp.asarray(a / (a + 2.0)))
    return _split_at(a, b, z, w, split)


_NEG_B_FROM = -5.0
r"""Below this ``b`` (for ``a`` up to `_CF_A_FROM`), `_negative_b` replaces the series.

`_small_z`'s terms carry :math:`(1-b)_k / k!`, which for very negative
:math:`b` grows like :math:`(|b| z)^k / k!` before it decays: 64 terms cover
:math:`|b| z \lesssim 10`. Over :math:`a \in [0.5, 8]` the series is still
accurate at :math:`b = -5` (`test_continuous_across_the_switches`
holds it to the continued fraction there at rtol :math:`10^{-13}`); its worst
error, just above :math:`z = 1/2`, grows steadily as :math:`b` falls.
"""

_NEG_B_STEPS = 128
"""Double steps of the continued fraction in `_negative_b`.

At very negative ``b`` and small ``a`` the fraction converges more slowly than
in `_large_b`: at ``a = 0.5, b = -1100``, 64 steps are visibly short of
converged. 128 converge there, and 256 change nothing; `test_very_negative_b`
covers ``a = 0.5, b = -1100`` at rtol 2e-12.
"""


def _negative_b(
    a: ScalarLike, b: ScalarLike, z: AnyArray, w: AnyArray | None, /
) -> AnyArray:
    r"""$B(a, b, z)$ for very negative $b$, by the continued fraction and the tail.

    No reflection -- it would need :math:`B(a, b)`, which diverges for
    :math:`b \le 0` -- and none needed: for :math:`b` this negative the fraction
    converges at every :math:`z \in [0, 1)` (tested against mpmath to rtol
    :math:`2\times10^{-12}` for :math:`a \in [0.01, 8]`,
    :math:`b \in [-1100, -5.5]` in `test_very_negative_b`). It is used up to
    :math:`z = 1/2`, and above that `_split_at` adds the binomial tail from
    :math:`w_0 = 1/2`, as `_large_z` does: the value is no better for it, but
    the fraction's :math:`a`-derivative loses digits near
    :math:`z = 1` (:math:`(0.16, -8.716, 1 - 10^{-9})`), and the tail's is tested
    to rtol :math:`2\times10^{-13}` there
    (`test_reverse_mode_parameter_gradients`). Below :math:`z = 1/2`
    the fraction's :math:`a`-derivative still loses digits as :math:`1/a` grows,
    several of them by :math:`a = 0.01`. The terms are formed in log space, as
    in `_large_b`, so a huge value that is still representable does not
    overflow on the way. :math:`z = 0` is a genuine zero; :math:`z = 1` the pole.
    """
    return _split_at(a, b, z, w, jnp.asarray(0.5), steps=_NEG_B_STEPS)


def _fraction_parts(
    a: AnyArrayLike,
    b: AnyArrayLike,
    xs: tuple[AnyArray, AnyArray | None],
    /,
    steps: int,
) -> tuple[AnyArray, AnyArray]:
    """``B(a, b, x)`` by the continued fraction as ``(log x^a (1-x)^b, h / a)``.

    ``xs`` is ``(x, 1 - x)``, the second ``None`` to form it from ``x``.
    """
    x, wx = xs
    log_x, log_wx = _logs(x, wx)
    log_front = a * log_x + b * log_wx
    return log_front, _continued_fraction(a, b, x, steps=steps) / a


Parts = Callable[[AnyArrayLike, AnyArrayLike, Any], tuple[AnyArray, AnyArray]]


def _log_of(log_scale: AnyArray, mant: AnyArray, /) -> AnyArray:
    """``log(mant * e^log_scale)``: ``-inf`` where ``mant`` is 0, `nan` below."""
    pos = mant > 0
    log_mant = jnp.log(jnp.where(pos, mant, 1.0))
    return jnp.where(  # type: ignore[no-any-return]
        pos, log_scale + log_mant, jnp.where(mant == 0, -jnp.inf, jnp.nan)
    )


def _value_of(log_scale: AnyArray, mant: AnyArray, /) -> AnyArray:
    """``mant * e^log_scale``: as a product while the scale is moderate.

    Through ``exp(log)`` only beyond that, so as not to spend ``|log| * eps``
    of accuracy on a round trip the common case does not need.
    """
    half_range = 0.5 * math.log(float(jnp.finfo(jnp.result_type(mant)).max))
    moderate = jnp.abs(log_scale) < half_range
    product = mant * jnp.exp(jnp.where(moderate, log_scale, 0.0))
    return jnp.where(moderate, product, jnp.exp(_log_of(log_scale, mant)))  # type: ignore[no-any-return]


@ft.partial(jax.custom_jvp, nondiff_argnums=(0,))
def _exp_of_log_term(
    parts: Parts, a: ScalarLike, b: ScalarLike, xs: Any, /
) -> AnyArray:
    r"""``mant * exp(log_scale)`` for ``parts(a, b, xs)``, with a safe reverse mode.

    Autodiff of :math:`e^L` hands :math:`L`'s graph the cotangent :math:`e^L`
    itself, which the fraction's recurrence or the binomial sum then amplifies:
    near the top of the float range, from about :math:`10^{297}`, the
    reverse-mode :math:`a`- and :math:`b`-gradients came out ``nan`` while the
    value and forward mode were fine. The tangent here is
    :math:`e^{L/2} \cdot \dot L(e^{L/2} \dot a, e^{L/2} \dot b)`, with
    :math:`L` the log of the value -- the same number, by linearity -- so
    neither side of the transposed map sees more than :math:`e^{L/2}`.

    Where the value is past the float range it is ``inf``; `_split_at` gives
    such a lane a tangent of 0, as at the pole, which also keeps it from making
    another lane's reverse-mode gradient ``nan`` (``0 * inf``) through the
    shared :math:`a` and :math:`b`.
    """
    return _value_of(*parts(a, b, xs))


@_exp_of_log_term.defjvp
def _exp_of_log_term_jvp(
    parts: Parts,
    primals: tuple[ScalarLike, ScalarLike, Any],
    tangents: tuple[ScalarLike, ScalarLike, Any],
    /,
) -> tuple[AnyArray, AnyArray]:
    a, b, xs = primals
    a_dot, b_dot, xs_dot = tangents
    log_scale, mant = parts(a, b, xs)
    log_value = _log_of(log_scale, mant)
    log_max = math.log(float(jnp.finfo(log_value.dtype).max))
    # False past the float range (and where the value is `nan`); True at -inf,
    # where the root is 0.
    finite = log_value <= log_max
    root = jnp.exp(jnp.where(finite, log_value, 0.0) / 2.0)

    # Per lane, so that each lane's tangent can be scaled by its own root, in
    # the shape and dtype of the primal computation (`jax.jvp` rejects a tangent
    # of another shape or dtype).
    lifted = jax.tree.map(lambda p: p + jnp.zeros_like(log_value), (a, b, xs))
    scaled = jax.tree.map(lambda t: t * root, (a_dot, b_dot, xs_dot))
    _, log_dot = jax.jvp(lambda aa, bb, xx: _log_of(*parts(aa, bb, xx)), lifted, scaled)
    return _value_of(log_scale, mant), root * log_dot


_SPLIT_MARGIN = 1e-4
r"""Relative distance above the split where `_split_at` hands over to the tail.

Closer to the split the tail is a small difference of larger terms, and its
third mixed derivatives (``a``, then ``z``, then ``z``) lose about
:math:`\epsilon/\delta` of relative accuracy, :math:`\delta` the distance
(6e-5 at :math:`\delta = 10^{-12}`, about 10^{-12} at :math:`10^{-4}`). The
fraction itself, held at ``z``, is accurate there: it converges a little past
the split. At most a tenth of the tail's width :math:`w_0 = 1 - s` though: for
:math:`a` past about :math:`10^4` that width is the same size as the margin, and
a fraction held at ``z`` that far past its switch point is wrong (an error of
0.45 at :math:`(21000, 0.05, 1 - 10^{-8})`).
"""


def _split_at(
    a: ScalarLike,
    b: ScalarLike,
    z: AnyArray,
    w: AnyArray | None,
    split: AnyArray,
    /,
    steps: int = _CF_STEPS,
) -> AnyArray:
    r"""Sum the fraction below ``split``; above it, the fraction there and the tail.

    .. math::

        B(a, b, z) = B(a, b, s) + \int_{1-z}^{w_0} u^{b-1}(1-u)^{a-1}\,du,
        \qquad w_0 = 1 - s,

    the tail by `_expand_from`. For `_large_a` and `_negative_b`. Near
    :math:`z = 1` the fraction's :math:`a`-derivative is a small remainder of
    :math:`1/a` against :math:`\partial_a \ln h`, and loses digits of it near
    :math:`(0.1, -5.01, 1 - 10^{-9})`; the tail's has no such cancellation.

    Each lane's fraction is at ``z`` at or below the split and at the split above
    it, so no scalar is shared between lanes. A shared :math:`B(a, b, s)` that
    overflowed, as it does for :math:`b` below about :math:`-218` at
    :math:`a = 50`, put ``0 * inf`` into the reverse-mode :math:`a`- and
    :math:`b`-gradients of the lanes below the split, whose values are finite.

    At :math:`z = 1` with :math:`b \le 0` the integral diverges: the pole is
    returned as ``inf``, and `_expand_from` takes :math:`w = 0` safely itself.
    At :math:`z = 0` the term is a genuine zero; ``log(0)`` is kept out of it,
    so that no ``0 * -inf`` reaches the parameter derivatives.
    """
    # 1 - split, not 2/(a+2): the identity needs w0 = 1 - s exactly, and the
    # two roundings missed by an ulp, which |b| (a+2)/2 then amplified, at
    # large a and very negative b.
    w0 = 1.0 - split
    pole = _is_one(z, w) & (b <= 0)
    above = z > split + jnp.minimum(_SPLIT_MARGIN * split, 0.1 * w0)
    tail_w = jnp.where(above, 1.0 - z if w is None else w, w0)
    tail = _expand_from(a, b, tail_w, w0, wide_b=True)
    at_0 = z == 0
    # At z = 0, a point below the split where z^a (1-z)^b cannot overflow
    # (|b| x <= 1/2): at the split itself (1 - s)^b overflowed for very negative
    # b, and its masked `inf` made the gradients `nan`.
    x_at_0 = 0.5 * split / (1.0 + jnp.abs(b))
    xs = jnp.where(at_0, x_at_0, jnp.where(above, split, z))
    # Below the split at large `a`, z can be close to 1: the caller's `w` keeps
    # its digits there.
    wxs = None if w is None else jnp.where(at_0, 1.0 - x_at_0, jnp.where(above, w0, w))
    term = _exp_of_log_term(ft.partial(_fraction_parts, steps=steps), a, b, (xs, wxs))
    direct = jnp.where(at_0, 0.0, term)
    total = direct + jnp.where(above, tail, 0.0)
    # Past the float range the value is `inf` and its tangent 0, as at the pole.
    # Without it the fraction's tangent, at the split, is finite and passed
    # through the sum: the a- and b-gradients at (2, -300, 0.999) were those at
    # z = 1/2, -2.4e87.
    total = jnp.where(jnp.isinf(total), jax.lax.stop_gradient(total), total)
    return jnp.where(pole, jnp.inf, total)  # type: ignore[no-any-return]


_SERIES, _CONTINUED_FRACTION, _LARGE_A, _NEGATIVE_B, _A_EQ_1, _EITHER = range(6)
"""Which evaluation `_incomplete_beta_core` runs; static, so it is compiled alone.

`_EITHER` is for a traced ``a`` or ``b``, whose branch is only known at run time:
`_dispatch` then switches between the others.
"""


def _branch_index(
    a: ScalarLike, b: ScalarLike, /, where: Callable[..., Any] = jnp.where
) -> ScalarLike:
    """Return the branch index (`_SERIES`, `_LARGE_A`, ...) for ``a`` and ``b``."""
    large_a = where(b >= _CF_A_B_MIN, _CONTINUED_FRACTION, _LARGE_A)
    small_a = where(b < _NEG_B_FROM, _NEGATIVE_B, _SERIES)
    return where(  # type: ignore[no-any-return]
        b > _CF_FROM, _CONTINUED_FRACTION, where(a > _CF_A_FROM, large_a, small_a)
    )


def _branch(a: ScalarLike, b: ScalarLike, /) -> int:
    """Pick the static branch for concrete ``a`` and ``b``, else `_EITHER`.

    Decided in the public wrapper, before `jax.custom_jvp` lifts every argument
    to a tracer: inside it, even a literal ``b`` is traced under `jit`, so a
    choice made there would always compile every branch.
    """
    if isinstance(a, jax.core.Tracer):
        return _EITHER
    if float(a) == 1.0:
        return _A_EQ_1
    if isinstance(b, jax.core.Tracer):
        return _EITHER
    # Plain Python floats through NumPy, the same table as `_branch_index`:
    # comparing a concrete jax array would be staged into an enclosing `jit`
    # trace and give a tracer.
    return int(_branch_index(float(a), float(b), np.where))


@ft.partial(jax.custom_jvp, nondiff_argnums=(3,))
def _incomplete_beta_core(
    a: ScalarLike,
    b: ScalarLike,
    z: AnyArrayLike,
    branch: int,
    w: AnyArray | None = None,
    /,
) -> AnyArray:
    r"""$B(a, b, z)$ for a static branch, with its derivative rule.

    For $a > 0$, any real $b$, and $z \in [0, 1]$; the arguments are already
    promoted (`_promote`), and ``w`` is the caller's $1 - z$ or ``None``. The
    JVP below differentiates ``.fun``, the plain implementation.
    """
    z = jnp.asarray(z)
    if branch == _A_EQ_1:
        return _a_eq_1(b, z, w)
    return (_series, _large_b, _large_a, _negative_b)[branch](a, b, z, w)  # type: ignore[no-any-return]


def _half_up(
    fn: Callable[..., AnyArray],
    /,
    *params: ScalarLike,
    z: AnyArray,
    w: AnyArray | None,
) -> AnyArray:
    """``fn(*params, z, w)``, in float32 and rounded once if ``z`` is half precision.

    Half precision has too few bits for Lentz's recurrence, the series'
    cancellations or the closed form at ``a == 1``, and too little range for
    `_large_z`'s rescale (`test_half_precision` and `test_a_eq_1_half_precision`
    pin the results). Done once, outside the custom JVPs, so every rule below
    sees float32 primals and the cast differentiates as itself. Python floats
    stay weak, which keeps their compiled graph small.
    """
    if jnp.dtype(z.dtype).itemsize >= 4:
        return fn(*params, z, w)
    f32 = jnp.float32
    up = [p if isinstance(p, float) else jnp.asarray(p, f32) for p in params]
    w_up = None if w is None else w.astype(f32)
    return fn(*up, z.astype(f32), w_up).astype(z.dtype)  # type: ignore[no-any-return]


_EXPRL_BAND = 0.5
"""Below this ``|x|``, `_a_eq_1` sums ``expm1(x) / x`` as a series.

Above it the direct quotient is accurate in value and in its first three
derivatives (tested to rtol 1e-12 either side of the band in
`test_a_eq_1_higher_b_derivatives_across_the_series_band`); below it, those
derivatives cancel.
"""


_LOG1P_UPTO = 0.3
"""Below this ``z``, `_log1m` uses ``log1p(-z)``; above it, ``log(1 - z)``.

XLA's CPU ``log1p`` is off by many ulp for arguments in
``(-0.42, -0.3)``, and the closed form multiplies that by ``|b L|``
(`test_a_eq_1_in_the_log1p_band`). From ``z = 0.3`` up, ``1 - z`` is exact to
within half an ulp, and `_log1m` adds back that half ulp, so ``log`` of it is
good to a few ulp; below, ``log1p`` is. In float32 the switch buys nothing,
since ``log1p`` is the better of the two there, but costs nothing either.
"""


def _log1m(z: AnyArray, /) -> AnyArray:
    """``log(1 - z)`` to a few ulp, ``-inf`` at ``z = 1``; see `_LOG1P_UPTO`."""
    small = z <= _LOG1P_UPTO
    # Double `where`: each side only ever sees arguments it is accurate and finite
    # on, so neither puts a non-finite derivative under the other's mask.
    via_log1p = jnp.log1p(-jnp.where(small, z, 0.0))
    z_big = jnp.where(small, 0.5, z)
    # `1 - z` rounds by up to half an ulp below z = 1/2, and the closed form
    # multiplies that by |b|. `(1 - w) - z` is that rounding error, exactly
    # (both subtractions are exact by Sterbenz), and `log(w + d) = log(w) + d/w`
    # to far below an ulp. It keeps the closed form at a = 1 within the 1e-13
    # that `test_a_eq_1_in_the_log1p_band` asserts on (0.3, 0.42] at b = -500;
    # without it the error there is above that. From z = 1/2 up `1 - z` is
    # exact and `d` is 0; its divisor is then 1, so z = 1 stays `-inf` rather
    # than `-inf + 0/0`.
    w = 1.0 - z_big
    d = (1.0 - w) - z_big
    via_log = jnp.log(w) + d / jnp.where(d == 0.0, 1.0, w)
    return jnp.where(small, via_log1p, via_log)  # type: ignore[no-any-return]


def _is_one(z: AnyArray, w: AnyArray | None, /) -> AnyArray:
    """``z == 1``, judged by the caller's ``w = 1 - z`` when there is one.

    With ``w`` given, ``z`` rounds to 1 long before ``w`` reaches 0, and the
    value there is finite: only ``w == 0`` is the endpoint (`_promote` has
    flushed a subnormal ``w`` to 0).
    """
    return z == 1.0 if w is None else w == 0.0


def _logs(z: AnyArray, w: AnyArray | None, /) -> tuple[AnyArray, AnyArray]:
    r"""``(log z, log(1 - z))``, with ``w`` the caller's ``1 - z`` or ``None``.

    Without ``w``, ``log z`` and `_log1m`. With it, each logarithm comes from
    whichever of ``z`` and ``w`` is at most 1/2, the one that holds the most
    digits: ``log z`` is `_log1m` of ``w`` above :math:`z = 1/2`, where
    ``log`` of ``z`` would carry its rounding, :math:`\epsilon/2`, which ``a``
    then multiplies; and ``log(1 - z)`` is ``log w`` there. Double `where`, as
    in `_log1m`, so that neither side sees the other's arguments.
    """
    if w is None:
        return jnp.log(z), _log1m(z)
    upper = z > 0.5
    z_low, w_up = jnp.where(upper, 0.5, z), jnp.where(upper, w, 0.5)
    log_z = jnp.where(upper, _log1m(w_up), jnp.log(z_low))
    log_w = jnp.where(upper, jnp.log(w_up), _log1m(z_low))
    return log_z, log_w


def _a_eq_1(b: ScalarLike, z: AnyArrayLike, w: AnyArray | None, /) -> AnyArray:
    r"""$B(1, b, z)$, in closed form.

    .. math::

        B(1, b, z) = \int_0^z (1-t)^{b-1}\,\mathrm{d}t
                   = \frac{1 - (1-z)^b}{b}
                   = \frac{1 - e^{x}}{b}
                   = -L\,\frac{\operatorname{expm1}(x)}{x},
        \qquad L = \ln(1-z),\ x = bL

    The removable singularity at $b = 0$ (where it is $-\ln(1-z)$) is handled
    by evaluating ``expm1(x) / x`` as its Taylor series near $x = 0$, by
    Horner. That changes the *formula* there rather than substituting a value,
    so every derivative in $b$ is right at $b = 0$ too, not just the value.
    Away from it, ``(1 - exp(x)) / b`` divides by $b$ rather than $x$, so that
    at $z = 1$ -- where $L = -\infty$ -- it is exactly $1/b$ for $b > 0$ and
    $+\infty$ for $b < 0$, instead of $\infty \cdot 0$. It is ``exp``, not
    ``expm1``, there: with $\lvert x \rvert \ge 1/2$ nothing cancels, and JAX
    differentiates ``expm1(x)`` as ``expm1(x) + 1``, which rounds $e^x$ to zero
    below $x \approx -37$ and so zeroes the mixed derivative
    $\partial_z \partial_b B$.
    """
    z = jnp.asarray(z)
    # `L` is clamped at z = 1 only, to the dtype's most negative finite value --
    # not for z > 1, where `log(1 - z)` is `nan` and must stay so -- and by a
    # double `where`, so that neither `0 * -inf` (at b = 0) nor the derivative
    # of a clamp at `-inf` reaches a value or a cotangent.
    at_1 = _is_one(z, w)
    _, log_w = _logs(jnp.where(at_1, 0.0, z), w)
    L = jnp.where(at_1, float(jnp.finfo(z.dtype).min), log_w)
    x = b * L
    near = jnp.abs(x) < _EXPRL_BAND
    # `|x| >= 1/2` implies `b != 0`, so these placeholders only keep the
    # unselected branch finite, so that no `0 * inf` reaches a cotangent.
    x_far = jnp.where(near, 0.0, x)
    b_far = jnp.where(near, 1.0, b)
    # Far from x = 0 the closed form is (1 - e^x) / b. For b < 0, x > 0 and e^x
    # overflows at x ~ 709.8 (88.7 in float32) while the value, ~e^x / |b|, need
    # not: it is written e^(x - log|b|) - 1/|b| there, with nothing to cancel
    # since x >= 1/2.
    negative = b < 0
    abs_b = jnp.abs(b_far)
    # Past the float range the value is `inf`, and the exponent is handed a
    # harmless 0 there: `exp` overflowing would give the b-gradient `inf - inf`,
    # `nan`, where every other path gives 0 on an `inf` lane. Tested by the
    # overflow itself, not by a threshold: in float32 the rounded `log(max)` is
    # one value above where `exp` overflows. Masked quotients take a harmless
    # divisor as well, since at z = 1 even a tiny `b` reaches this branch and
    # the derivative of `1 / b` overflows.
    log_value = x_far - jnp.log(abs_b)
    over = jnp.isinf(jnp.exp(jax.lax.stop_gradient(log_value)))
    far_negative = jnp.where(
        over,
        jnp.inf,
        jnp.exp(jnp.where(over, 0.0, log_value)) - 1.0 / jnp.where(over, 1.0, abs_b),
    )
    far_positive = (1.0 - jnp.exp(jnp.where(negative, 0.0, x_far))) / jnp.where(
        negative, 1.0, b_far
    )
    far = jnp.where(negative, far_negative, far_positive)
    x_near = jnp.where(near, x, 0.0)
    series = _EXPRL_COEFFS[0]
    for c in _EXPRL_COEFFS[1:]:
        series = series * x_near + c
    # At z = 1 the series branch is taken only for |b| below ~1e-308, where the
    # value is +inf either way (a pole for b <= 0; 1/b overflows for b > 0). It
    # is returned directly rather than as `-L * series` with an infinite `L`,
    # which would multiply a masked branch by `-inf` in the mixed derivatives.
    near_value = jnp.where(at_1, jnp.inf, -L * series)
    out = jnp.where(near, near_value, far)
    # b = -inf: x = +inf and `far` is inf / -inf. The integral of (1-t)^(-inf)
    # diverges for any z > 0; at z = 0 it is empty.
    infinite_b = jnp.where(z > 0, jnp.where(b > 0, 0.0, jnp.inf), 0.0)
    return jnp.where(jnp.isinf(b), infinite_b, out)  # type: ignore[no-any-return]


def incomplete_beta(
    a: ScalarLike,
    b: ScalarLike,
    z: AnyArrayLike,
    /,
    *,
    one_minus_z: AnyArrayLike | None = None,
) -> AnyArray:
    r"""Unregularized incomplete beta function :math:`B(a, b, z)`.

    .. math::

        B(a, b, z) = \int_0^z t^{a-1}(1-t)^{b-1}\,\mathrm{d}t

    the DLMF 8.17.1 form. There is no `scipy.special` counterpart: SciPy's
    ``betainc`` is the *regularized* :math:`I_z(a, b)`, and the two differ by
    the complete beta function :math:`B(a, b)`.

    Reconstructing this as ``beta(a, b) * betainc(a, b, z)`` works only for
    :math:`b > 0`. For :math:`b \le 0` ``betainc`` is `nan` (or, at
    :math:`b = 0`, pairs a pole of the complete beta function with a zero), so
    that route returns `nan` over a domain this function handles without
    difficulty.

    Parameters
    ----------
    a
        First parameter. Must be positive, and scalar.
    b
        Second parameter. **Any real value**, including zero and negative --
        which is the reason this function exists. Scalar.
    z
        Upper limit of integration, in :math:`[0, 1]`. Any shape.
    one_minus_z
        Optional :math:`1 - z`, computed by the caller to full precision. Near
        :math:`z = 1`, ``1 - z`` formed from a rounded ``z`` keeps only the
        digits ``z`` can hold -- for :math:`z = x/(1+x)` at :math:`x = 10^8`,
        half of them -- and for :math:`b \le 0`, where the value grows like
        :math:`(1-z)^b` (or :math:`-\ln(1-z)`), the value keeps no more. It is
        used in place of ``1 - z`` above :math:`z = 1/2` and as the argument of
        the reflected continued fraction; elsewhere ``z`` holds the digits and
        is used. A ``one_minus_z`` subnormal in the dtype it is evaluated in
        (float32 for half precision) counts as 0, the endpoint.
        Broadcast with ``z``. The :math:`z`-derivative takes the tangent of
        ``z`` below :math:`z = 1/2` and minus that of ``one_minus_z`` above, so
        differentiate the two together.

    Returns
    -------
    Array
        Shaped like ``z``, broadcast with ``one_minus_z`` if given.

    See Also
    --------
    scipy.special.betainc : the regularized form, :math:`I_z(a, b)`.
    jax.scipy.special.hyp2f1 : expresses this via DLMF 8.17.7, at the cost of
        a data-dependent `jax.lax.while_loop`.

    Notes
    -----
    Two fixed-length series, switched at :math:`z = 1/2`, each converging like
    :math:`2^{-k}`; see `_small_z` and `_large_z`. Outside :math:`a \le 8`,
    :math:`-5 \le b \le 10` their binomial coefficients cancel or grow, and
    three fixed-length methods take over: the continued fraction with
    reflection (`_large_b`: :math:`b > 10`, or :math:`a > 8` with
    :math:`b \ge 0.1`), `_large_a` (:math:`a > 8`, :math:`b < 0.1`), and the
    continued fraction without reflection (`_negative_b`: :math:`a \le 8`,
    :math:`b < -5`).

    The tested tolerance of each regime is in the accuracy-and-domains
    reference page.

    The :math:`z`-derivative is supplied by a `jax.custom_jvp` and is exact and
    O(1) -- by Leibniz it is just the integrand at the endpoint,
    :math:`z^{a-1}(1-z)^{b-1}` -- rather than differentiating through 64 terms.
    It is a `custom_jvp` rather than a `custom_vjp` so that `jax.hessian`'s
    ``jacfwd(jacrev(...))`` still composes. The rules sit on inner cores:
    `incomplete_beta` itself is a plain function that dispatches between them,
    so it has no ``.fun`` or ``.defjvp`` of its own.

    When ``a`` is a concrete 1 (a Python or NumPy scalar, or a concrete 0-d
    array; not a traced value) the integral is elementary,
    :math:`(1 - (1-z)^b)/b`, and that closed form replaces the series or
    continued fraction; see `_a_eq_1`. It carries the same exact
    :math:`z`-derivative rule, and its ``b``-derivative is autodiff of the
    closed form, which is elementary. A traced ``a`` cannot be inspected and
    takes the branch dispatch below even at 1: as accurate there as the branch
    it takes, but slower, so keep ``a`` concrete for the closed form.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import jax.scipy.special as jsp
    >>> import spexial as sp

    It agrees with the regularized form wherever that is defined, including
    close to the :math:`z \to 1` endpoint:

    >>> a, b = 2.0, 1.5
    >>> z = jnp.asarray([0.3, 0.999])
    >>> bool(
    ...     jnp.allclose(
    ...         sp.incomplete_beta(a, b, z), jsp.beta(a, b) * jsp.betainc(a, b, z)
    ...     )
    ... )
    True

    But unlike that product it stays finite for ``b <= 0``:

    >>> round(float(sp.incomplete_beta(2.0, 0.0, jnp.asarray(0.5))), 8)
    0.19314718

    >>> bool(jnp.isnan(jsp.beta(2.0, 0.0) * jsp.betainc(2.0, 0.0, 0.5)))
    True

    With ``a`` a literal 1 the integral is elementary, and that closed form is
    used instead:

    >>> round(float(sp.incomplete_beta(1.0, 0.0, jnp.asarray(0.5))), 8)
    0.69314718

    Near :math:`z = 1`, pass ``one_minus_z`` as well. At :math:`z = x/(1+x)`,
    :math:`B(2, -1, z) = x - \ln(1+x)`, which is 99999999999967.76 at
    :math:`x = 10^{14}`:

    >>> x = 1e14
    >>> z, w = x / (1 + x), 1 / (1 + x)
    >>> round(float(sp.incomplete_beta(2.0, -1.0, z, one_minus_z=w)), 1)
    99999999999967.8

    From ``z`` alone it is 0.08% high, the rounding of ``z`` amplified:

    >>> round(float(sp.incomplete_beta(2.0, -1.0, z)) / 1e14, 4)
    1.0008

    """
    if np.ndim(a) != 0 or np.ndim(b) != 0:
        # The branch dispatch cannot broadcast `a` or `b` (it raises inside its
        # `scan`), so say so here, for every `a`, rather than answer for some only.
        msg = (
            "incomplete_beta: `a` and `b` must be scalars, got shapes "
            f"{np.shape(a)} and {np.shape(b)}"
        )
        raise TypeError(msg)
    branch = _branch(a, b)
    a, b, z, w = _promote(a, b, z, one_minus_z)
    if branch == _A_EQ_1 and not isinstance(a, float) and not a.weak_type:
        z = z.astype(z.dtype)  # a strong `a` makes the result strong, as elsewhere
    if branch == _EITHER:
        return _half_up(_dispatch, a, b, z=z, w=w)
    return _half_up(
        lambda aa, bb, zz, ww: _incomplete_beta_core(aa, bb, zz, branch, ww),
        a,
        b,
        z=z,
        w=w,
    )


def _dispatch(
    a: ScalarLike, b: ScalarLike, z: AnyArray, w: AnyArray | None, /
) -> AnyArray:
    """Pick the branch at run time, for a traced ``a`` or ``b``.

    The `switch` sits outside the custom JVP, each branch its own static
    `_incomplete_beta_core`: inside, the rule's `jvp` of a batched `switch`
    leaves a `stop_gradient` in the linearized program that JAX cannot
    transpose, so ``grad`` of a `vmap` over ``a`` or ``b`` raised.
    """
    index = _branch_index(a, b)
    # Under `vmap` the `switch` becomes a `select` that runs every branch on
    # every lane; the batched `switch` selects each lane's cotangent after the
    # branches' transposes, so an unselected branch's `nan` does not reach the
    # gradients (`test_vmap_over_b_across_the_switch_has_finite_gradients`).
    branches = [ft.partial(_incomplete_beta_core, a, b, z, k, w) for k in range(4)]
    return jax.lax.switch(index, branches)  # type: ignore[no-any-return]


def _promote(
    a: ScalarLike, b: ScalarLike, z: AnyArrayLike, w: AnyArrayLike | None, /
) -> tuple[ScalarLike, ScalarLike, AnyArray, AnyArray | None]:
    """Make ``a``, ``b``, ``z`` and ``w`` floating, and the strong ones of one dtype.

    Integer ``z`` becomes float (otherwise it carries its dtype into the
    continued fraction's switch point and truncates it to zero), then takes
    ``result_type(a, b, z)`` (GH-66), or ``result_type(a, b, z, w)`` with
    ``w``. Integer ``a`` and ``b`` become float too
    -- an integer seeding a `scan` carry that a float then updates is a type
    error, and an integer primal has a ``float0`` tangent the custom JVP
    cannot build -- and a *strong* ``a`` or ``b`` of another dtype is cast to
    the common one, for the same reason (float32 ``a`` with float64 ``b``).
    Weak parameters -- Python floats -- are left alone: they never change a
    carry's type, and casting them down to a float32 ``z`` would compute the
    parameter-only quantities (the switch point, the complete beta function)
    in float32 for nothing, at ``b * eps`` cost.

    ``w``, the caller's ``1 - z`` if given, promotes as ``z + w`` would with
    ``z`` already floating (an integer ``0`` keeps a float32 ``z``, and an
    integer ``z`` has become the default float) and is broadcast with ``z``.
    """
    z = jnp.asarray(z)
    if not jnp.issubdtype(z.dtype, jnp.inexact):
        z = z.astype(jnp.result_type(float))  # the default float, x64 or not
    w = None if w is None else jnp.asarray(w) + jnp.zeros_like(z, shape=())
    dtype = jnp.result_type(a, b, z, *([] if w is None else [w]))
    if dtype != z.dtype:
        z = z.astype(dtype)
    if w is not None:
        z, w = jnp.broadcast_arrays(z, w if w.dtype == dtype else w.astype(dtype))
        # XLA on CPU flushes a subnormal `w` to 0, but not where it folds a
        # constant `w` under `jit`, where that gave a finite wrong value; this
        # flushes it in both, so a subnormal `w` is the endpoint z = 1. The
        # value is 0 but the tangent is kept, and half precision is evaluated
        # in float32, so only a float32 subnormal counts.
        tiny = jnp.finfo(jnp.promote_types(dtype, jnp.float32)).tiny
        w = jnp.where(jnp.abs(w) < tiny, w - jax.lax.stop_gradient(w), w)

    def match(p: ScalarLike, /) -> ScalarLike:
        if isinstance(p, int | float):
            return float(p)  # a weak float
        p = jnp.asarray(p)
        if p.weak_type and jnp.issubdtype(p.dtype, jnp.inexact):
            return p
        return p.astype(dtype)

    return match(a), match(b), z, w


@jax.custom_jvp
def _pow(x: AnyArrayLike, y: ScalarLike, /) -> AnyArray:
    """``x ** y`` for ``x >= 0``, with every x-derivative exact at ``x = 0``.

    JAX differentiates a float-exponent power as ``y x^(y-1)``, which at
    ``x = 0`` is ``0 * inf`` once differentiation has brought ``y`` to 0 --
    upstream's deliberate reading of ``**`` on floats as the real function
    ``x^y``, not differentiable at (0, 0) (jax-ml/jax#14397). For an integer
    ``y = n >= 0`` that made the z-rule's derivatives from order ``n + 2`` on
    ``nan`` at the endpoint (GH-73). Here the x-derivative of ``x^0`` at
    ``x = 0`` is 0 exactly, and the rule recurses through `_pow`, so every order
    meets that case in turn.
    """
    return jnp.asarray(x) ** y


@ft.partial(_pow.defjvp, symbolic_zeros=True)
def _pow_jvp(
    primals: tuple[AnyArrayLike, ScalarLike],
    tangents: tuple[AnyArrayLike | SymbolicZero, ScalarLike | SymbolicZero],
    /,
) -> tuple[AnyArray, AnyArray]:
    x, y = primals
    x_dot, y_dot = tangents
    out = _pow(x, y)
    # Only at x = 0: guarding y = 0 alone would also zero the y-derivative of
    # this, y x^(y-1) -> x^(y-1), at every x -- the bug that removed JAX's own
    # special case (jax-ml/jax#12033). Doubly, so the masked 0 * inf cannot
    # reach a cotangent.
    corner = (x == 0) & (y == 0)
    dx = jnp.where(corner, 0.0, y * _pow(jnp.where(corner, 1.0, x), y - 1.0))
    # d/dy x^y = log(x) x^y, which is 0 at x = 0 for y > 0; `log` of a safe
    # value there, as JAX does.
    dy = jnp.log(jnp.where(x == 0, 1.0, x)) * out
    # A zero tangent drops its term: dx overflows at tiny x (y x^(y-1)) where
    # only y is differentiated, and inf * 0 would be nan.
    out_dot = jnp.zeros_like(out)
    if not isinstance(x_dot, SymbolicZero):
        out_dot = out_dot + dx * x_dot
    if not isinstance(y_dot, SymbolicZero):
        out_dot = out_dot + dy * y_dot
    return out, out_dot


@ft.partial(_incomplete_beta_core.defjvp, symbolic_zeros=True)
def _incomplete_beta_jvp(
    branch: int,
    primals: tuple[ScalarLike, ScalarLike, AnyArray, AnyArray | None],
    tangents: tuple[
        ScalarLike | SymbolicZero,
        ScalarLike | SymbolicZero,
        AnyArray | SymbolicZero,
        AnyArray | SymbolicZero | None,
    ],
    /,
) -> tuple[AnyArray, AnyArray]:
    a, b, z, w = primals
    a_dot, b_dot, z_dot, w_dot = tangents

    # The a/b tangents are only needed when the parameters are themselves
    # differentiated; there is no cheap closed form, so fall back to autodiff of
    # the implementation. Skipped entirely in the common case, where the
    # differentiation is with respect to position at fixed a and b. When it does
    # run, the primal comes from the same `jvp`, not a second evaluation.
    #
    # It is checkpointed, and so is each scan step. Reverse-mode through
    # `_dispatch`'s `switch` makes every branch emit the same set of residuals,
    # zero-filling the others', so the series branch would allocate the
    # continued fraction's per-step carries (64 x the points) just to discard
    # them; checkpointed, its residuals are its inputs. Inside the recomputed
    # forward pass a scan would still store every step's intermediates, so the
    # steps are checkpointed too and only the carry is kept per step
    # (`test_traced_gradient_keeps_one_carry_per_step`). That makes the a/b
    # gradient faster and its memory and second-derivative compile smaller. Only
    # this `jvp`: checkpointing the whole core also recomputed the primal in a
    # z-gradient.
    a_zero, b_zero = isinstance(a_dot, SymbolicZero), isinstance(b_dot, SymbolicZero)
    if a_zero and b_zero:
        # Through the custom JVP itself, not the implementation: differentiated
        # again, the primal then takes this rule too. Through the implementation
        # it differentiated the raw series -- many times the flops of a traced-b
        # second z-derivative -- and its z**a at z = 0, a = 2 is `0 * inf` by the fifth,
        # which jax 0.12 no longer pruned inside `_dispatch`'s `switch`: `nan`.
        primal_out = _incomplete_beta_core(a, b, z, branch, w)
        tangent_out = jnp.zeros_like(primal_out)
    else:
        primal_out, tangent_out = jax.jvp(
            jax.checkpoint(
                lambda aa, bb: _incomplete_beta_core.fun(aa, bb, z, branch, w)
            ),
            (a, b),
            (
                jnp.zeros_like(a) if a_zero else a_dot,
                jnp.zeros_like(b) if b_zero else b_dot,
            ),
        )

    # d/dz B(a, b, z) = z^(a-1) (1-z)^(b-1): the integrand at the endpoint.
    # With the caller's `w`, the tangent of z is taken from z below z = 1/2 and
    # as minus that of w above, as the value takes its digits; the two agree
    # whenever w = 1 - z is differentiated with z.
    z_zero = isinstance(z_dot, SymbolicZero)
    w_zero = w is None or isinstance(w_dot, SymbolicZero)
    if not (z_zero and w_zero):
        if w is None:
            dz = z_dot
        else:
            lower = z <= 0.5
            dz = jnp.where(lower, 0.0 if z_zero else z_dot, 0.0 if w_zero else -w_dot)
        tangent_out = tangent_out + _integrand(a, b, z, w) * dz

    return primal_out, tangent_out


def _integrand(
    a: ScalarLike, b: ScalarLike, z: AnyArrayLike, w: AnyArray | None, /
) -> AnyArray:
    """``z^(a-1) (1-z)^(b-1)``, the z-derivative of ``B(a, b, z)``.

    Concrete exponents without ``w`` keep the plain product of powers where it
    is safe. For a traced ``a`` or ``b``, a given ``w``, and where it is not, the
    two factors are formed apart while each is in the float range (``z^(a-1)``
    by `_pow`, ``(1-z)^(b-1)`` by `_pow` above ``z = 1/2`` where ``1 - z`` is
    exact, by the exponential of `_log1m` below it), and as one exponential,
    ``exp((a-1) log z + (b-1) log(1-z))``, where one factor is out of it:
    formed apart, one factor underflowed and the other overflowed at large ``a``
    and very negative ``b``, and their product was ``0 * inf = nan`` where the
    derivative is 4.0, at (1100, -1100, 1/2). The exponential alone spends
    ``|log product| * eps`` on its round trip, and its z-derivatives lose
    ``eps / z^(k-2)`` at tiny ``z`` for an integer ``a``. ``log(1-z)`` is
    `_log1m`, so the ``b``-derivative keeps full precision as ``z -> 0``
    (GH-68). At ``z = 0`` and ``z = 1`` `_pow` takes over, whose derivatives are
    exact at a zero base (GH-73). Each side is handed exponents of 0 where it is
    not selected, so neither puts an ``inf`` under the other's mask. Half
    precision arrives already in float32 (`_half_up`): at float16 ``z = 0.95``,
    ``(1-z)^-4`` alone is past float16's range while the derivative is not.

    With the caller's ``w``, ``z^(a-1)`` above ``z = 1/2`` is
    ``exp((a-1) log z)`` with ``log z`` from ``w``: a power of ``z`` would carry
    the rounding of ``z`` times ``a - 1``.
    """
    z = jnp.asarray(z)
    # Concrete a and b without w keep the plain product of powers where it is
    # safe, as its constant exponents XLA simplifies (to z * rsqrt(1 - z) at
    # (2, 1.5)): the exponential costs several times the flops of that
    # z-gradient. Safe means either
    # exponents of one sign -- both factors <= 1, or both >= 1, so a factor
    # leaves the float range only where the product does too -- or exponents
    # too small for a factor to leave it where the other differs from 1: the
    # nearest z gets to 1 is an ulp, 2^-(nmant+1), so |q| <= maxexp / (nmant+1)
    # keeps (1-z)^q in range (19 in float64, 5 in float32), and z^p with |p|
    # that small leaves it only below 2^-(nmant+1), where 1 - z is exactly 1. A
    # bound of log(max)/log 2 instead left (1-z)^-1023 at z = 0.502 to overflow
    # while z^1023 could not bring it back: inf where the derivative is 3583.
    if (
        w is None
        and not isinstance(a, jax.core.Tracer)
        and not isinstance(b, jax.core.Tracer)
    ):
        p, q = float(a) - 1.0, float(b) - 1.0
        info = jnp.finfo(z.dtype)
        small = info.maxexp / (info.nmant + 1)
        if p * q >= 0 or (abs(p) <= small and abs(q) <= small):
            return _pow(z, a - 1.0) * _pow(1.0 - z, b - 1.0)  # type: ignore[no-any-return]
    end = (z == 0) | _is_one(z, w)
    inner_z = jnp.where(end, 0.5, z)
    inner_w = 1.0 - inner_z if w is None else jnp.where(end, 0.5, w)
    p, q = jnp.where(end, 0.0, a - 1.0), jnp.where(end, 0.0, b - 1.0)
    log_z, log_1mz = _logs(inner_z, None if w is None else inner_w)
    # Where both factors are in range, form them apart: the exponential spends
    # |log product| * eps on its round trip (23 eps at (3, -5, 0.99) with traced
    # b), the powers about one ulp each. `1 - z` is exact from 1/2 up; below it
    # the exponential of `_log1m` keeps its derivatives (see above).
    in_range = -math.log(float(jnp.finfo(inner_z.dtype).tiny))
    apart = (jnp.abs(p * log_z) < in_range) & (jnp.abs(q * log_1mz) < in_range)
    upper = inner_z >= 0.5
    p_a, q_a = jnp.where(apart, p, 0.0), jnp.where(apart, q, 0.0)
    factor = jnp.where(
        upper,
        _pow(jnp.where(upper, inner_w, 1.0), jnp.where(upper, q_a, 0.0)),
        jnp.exp(jnp.where(upper, 0.0, q_a) * log_1mz),
    )
    if w is None:
        z_factor = _pow(inner_z, p_a)
    else:
        z_factor = jnp.where(
            upper,
            jnp.exp(jnp.where(upper, p_a, 0.0) * log_z),
            _pow(jnp.where(upper, 0.5, inner_z), jnp.where(upper, 0.0, p_a)),
        )
    inner = jnp.where(apart, z_factor * factor, jnp.exp(p * log_z + q * log_1mz))
    end_z = jnp.where(end, z, 0.5)
    end_w = 1.0 - end_z if w is None else jnp.where(end, w, 0.5)
    at_end = _pow(end_z, jnp.where(end, a - 1.0, 0.0)) * _pow(
        end_w, jnp.where(end, b - 1.0, 0.0)
    )
    return jnp.where(end, at_end, inner)  # type: ignore[no-any-return]
