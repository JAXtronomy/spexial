"""The hyperbolic secant, with a gradient that stays finite and accurate.

Neither NumPy, `jax.numpy` nor `scipy.special` has `sech`; see `sech` for why
``1 / jnp.cosh(x)`` is not enough and what this does instead.
"""

__all__ = ["sech"]

from typing import Any

import jax
import jax.numpy as jnp

from .custom_types import AnyArray, AnyArrayLike
from spexial._src.dtype import as_float, cast_like


@jax.custom_jvp
def sech(x: AnyArrayLike, /) -> AnyArray:
    r"""Compute the hyperbolic secant :math:`\mathrm{sech}(x) = 1/\cosh(x)`.

    There is no `scipy.special` counterpart; `mpmath.sech` is the reference the
    test suite uses.

    Written ``1 / jnp.cosh(x)`` the value is only good to about :math:`6\times10^{-14}`
    in float64 and the gradient is `nan` from :math:`|x| \approx 710` (89 in
    float32), and wrong before that. This evaluates :math:`2/(e + 1/e)` with
    :math:`e = \exp(|x|)`, which loses nothing to the overflow of `e`: it gives
    the correct limit 0. The derivative :math:`-\mathrm{sech}(x)\tanh(x)` is
    supplied by hand, because differentiating the value form loses the
    gradient's relative accuracy near zero. See *Accuracy and domains* in the
    documentation for the numbers.

    Real input only; a complex argument raises `ValueError`.

    Reference: https://dlmf.nist.gov/4.28 for the definition and
    https://dlmf.nist.gov/4.34 for the derivative.

    Parameters
    ----------
    x
        Argument, of any shape. Evaluated elementwise. Integers and bools are
        promoted to a strong float of the default width, so ``sech(2)`` is
        strongly typed; a floating argument keeps its dtype, and a Python float
        stays weakly typed, as in `jax.numpy`.

    Returns
    -------
    Array
        :math:`\mathrm{sech}(x)`, in ``[0, 1]``. ``sech(inf)`` and
        ``sech(-inf)`` are ``0``, and ``nan`` stays ``nan``.

    Examples
    --------
    >>> import jax
    >>> import jax.numpy as jnp
    >>> import spexial as sp

    >>> float(sp.sech(0.0))
    1.0

    The gradient is finite where ``1 / jnp.cosh`` gives `nan`:

    >>> float(jax.grad(lambda x: 1 / jnp.cosh(x))(800.0))
    nan
    >>> float(jax.grad(sp.sech)(800.0))
    -0.0

    """
    x = jnp.asarray(x)
    if not jnp.issubdtype(x.dtype, jnp.inexact):
        x = x.astype(float)  # a strong float of the default width; see Parameters
    if jnp.iscomplexobj(x):
        msg = f"sech is only implemented for real x, got dtype {x.dtype}"
        raise ValueError(msg)
    # |x|, so that `1 / e` is a subnormal added to a far larger `e` for either
    # sign: `exp(x)` just below -708.4 is itself a subnormal that eager
    # evaluation flushes to 0. float16 and bfloat16 run in float32 (`as_float`).
    e = jnp.exp(jnp.abs(as_float(x, keep_weak=True)))
    return cast_like(2 / (e + 1 / e), x)


@sech.defjvp
def _sech_jvp(primals: tuple[Any], tangents: tuple[Any]) -> tuple[AnyArray, AnyArray]:
    r""":math:`\mathrm{sech}'(x) = -\mathrm{sech}(x)\tanh(x)`, by hand."""
    # `jvp` and `jacfwd` hand the rule a bare Python float.
    (x,), (dx,) = (jnp.asarray(v) for v in primals), tangents
    xw = as_float(x, keep_weak=True)
    s = sech(xw)
    return cast_like(s, x), cast_like(
        -s * jnp.tanh(xw) * jnp.asarray(dx).astype(xw.dtype), x
    )
