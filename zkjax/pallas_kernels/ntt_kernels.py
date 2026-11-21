"""Pallas kernels for Number Theoretic Transform (NTT), INTT, and Coset LDE."""

from __future__ import annotations

from functools import lru_cache, partial
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
import numpy as np

from zkjax.field import BABYBEAR, PrimeField
from zkjax.pallas_kernels.common import (
    mod_reduce_in_kernel,
    next_power_of_two,
    use_pallas_interpret,
)


@lru_cache(maxsize=None)
def bit_reverse_indices(n: int) -> jax.Array:
    """Compute bit-reversal permutation indices for length n = 2^k."""
    if n <= 1:
        return jnp.zeros((n,), dtype=jnp.int32)
    k = n.bit_length() - 1
    idx = np.arange(n, dtype=np.int32)
    rev = np.zeros(n, dtype=np.int32)
    for _ in range(k):
        rev = (rev << 1) | (idx & 1)
        idx >>= 1
    return jnp.asarray(rev, dtype=jnp.int32)


def _ntt_butterfly_stage_kernel(
    u_ref, v_ref, tw_ref, u_out_ref, v_out_ref, *, modulus: int
) -> None:
    """Pallas kernel computing one Cooley-Tukey radix-2 butterfly stage on a 1D tile."""
    u = u_ref[...]
    v = v_ref[...]
    tw = tw_ref[...]
    t = mod_reduce_in_kernel(v * tw, modulus)
    s = u + t
    d = u - t
    u_out_ref[...] = jnp.where(s >= modulus, s - modulus, jnp.mod(s, modulus))
    v_out_ref[...] = jnp.where(d < 0, d + modulus, jnp.mod(d, modulus))


@lru_cache(maxsize=None)
def _compiled_butterfly_pallas(
    half_n: int, blk: int, modulus: int, interpret: bool
):
    num_blocks = half_n // blk
    kernel = partial(_ntt_butterfly_stage_kernel, modulus=modulus)
    call_fn = pl.pallas_call(
        kernel,
        out_shape=[
            jax.ShapeDtypeStruct((half_n,), jnp.int64),
            jax.ShapeDtypeStruct((half_n,), jnp.int64),
        ],
        grid=(num_blocks,),
        in_specs=[
            pl.BlockSpec((blk,), lambda i: (i,)),
            pl.BlockSpec((blk,), lambda i: (i,)),
            pl.BlockSpec((blk,), lambda i: (i,)),
        ],
        out_specs=[
            pl.BlockSpec((blk,), lambda i: (i,)),
            pl.BlockSpec((blk,), lambda i: (i,)),
        ],
        interpret=interpret,
    )
    return jax.jit(call_fn)


def _run_butterfly_stage_pallas(
    x: jax.Array,
    twiddles: jax.Array,
    m: int,
    modulus: int,
    interpret: bool | None = None,
) -> jax.Array:
    """Run one radix-2 butterfly stage for half-block size `m` using cached `pallas_call`."""
    n = x.shape[0]
    half_n = n // 2
    num_groups = n // (2 * m)
    grouped = x.reshape(num_groups, 2, m)
    u_flat = grouped[:, 0, :].reshape(half_n)
    v_flat = grouped[:, 1, :].reshape(half_n)
    tw_flat = jnp.broadcast_to(twiddles[None, :], (num_groups, m)).reshape(half_n)

    blk = min(256, half_n)
    runner = _compiled_butterfly_pallas(
        half_n, blk, modulus, use_pallas_interpret(interpret)
    )
    u_out, v_out = runner(u_flat, v_flat, tw_flat)

    return jnp.stack(
        [u_out.reshape(num_groups, m), v_out.reshape(num_groups, m)], axis=1
    ).reshape(n)


def pallas_ntt(
    coeffs: jax.Array,
    field: PrimeField = BABYBEAR,
    inverse: bool = False,
    interpret: bool | None = None,
) -> jax.Array:
    """Radix-2 Cooley-Tukey NTT / INTT executed via staged Pallas butterfly kernels."""
    x = field.to_field(coeffs).reshape(-1)
    n = x.shape[0]
    if n <= 1:
        return x
    if (n & (n - 1)) != 0:
        raise ValueError(f"NTT length must be a power of 2, got {n}")

    omega = field.root_of_unity(n)
    if inverse:
        omega = pow(omega, field.modulus - 2, field.modulus)

    half_n = n // 2
    powers_np = np.empty(half_n, dtype=np.int64)
    cur = 1
    for i in range(half_n):
        powers_np[i] = cur
        cur = (cur * omega) % field.modulus
    omega_powers = jnp.asarray(powers_np, dtype=jnp.int64)

    rev_idx = bit_reverse_indices(n)
    x = x[rev_idx]

    k = n.bit_length() - 1
    for s in range(k):
        m = 1 << s
        stride = half_n // m
        twiddles = omega_powers[::stride]
        x = _run_butterfly_stage_pallas(
            x, twiddles, m=m, modulus=field.modulus, interpret=interpret
        )

    if inverse:
        n_inv = pow(n, field.modulus - 2, field.modulus)
        x = field.mul(x, n_inv)

    return x


def pallas_intt(
    evals: jax.Array,
    field: PrimeField = BABYBEAR,
    interpret: bool | None = None,
) -> jax.Array:
    """Inverse Number Theoretic Transform (interpolates evaluations into coefficients)."""
    return pallas_ntt(evals, field=field, inverse=True, interpret=interpret)


def pallas_coset_lde(
    coeffs_or_evals: jax.Array,
    blowup_factor: int = 4,
    from_evals: bool = False,
    field: PrimeField = BABYBEAR,
    interpret: bool | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Compute a shifted-coset Low-Degree Extension (LDE) using Pallas NTT kernels."""
    arr = field.to_field(coeffs_or_evals).reshape(-1)
    n = next_power_of_two(arr.shape[0])
    if arr.shape[0] < n:
        arr = jnp.pad(arr, (0, n - arr.shape[0]))

    coeffs = pallas_intt(arr, field=field, interpret=interpret) if from_evals else arr

    g = field.generator
    g_powers_np = np.empty(n, dtype=np.int64)
    cur = 1
    for i in range(n):
        g_powers_np[i] = cur
        cur = (cur * g) % field.modulus
    shifted_coeffs = field.mul(coeffs, jnp.asarray(g_powers_np, dtype=jnp.int64))

    ext_n = n * blowup_factor
    padded_coeffs = jnp.pad(shifted_coeffs, (0, ext_n - n))
    lde_evals = pallas_ntt(padded_coeffs, field=field, interpret=interpret)
    return lde_evals, coeffs


def _mobius_butterfly_stage_kernel(
    u_ref, v_ref, u_out_ref, v_out_ref, *, modulus: int, inverse: bool
) -> None:
    """Pallas kernel computing one radix-2 Boolean hypercube Möbius/Zeta butterfly stage."""
    u = u_ref[...]
    v = v_ref[...]
    u_out_ref[...] = u
    if inverse:
        s = v + u
        v_out_ref[...] = jnp.where(s >= modulus, s - modulus, jnp.mod(s, modulus))
    else:
        d = v - u
        v_out_ref[...] = jnp.where(d < 0, d + modulus, jnp.mod(d, modulus))


@lru_cache(maxsize=None)
def _compiled_mobius_pallas(
    half_n: int, blk: int, modulus: int, inverse: bool, interpret: bool
):
    num_blocks = half_n // blk
    kernel = partial(_mobius_butterfly_stage_kernel, modulus=modulus, inverse=inverse)
    call_fn = pl.pallas_call(
        kernel,
        out_shape=[
            jax.ShapeDtypeStruct((half_n,), jnp.int64),
            jax.ShapeDtypeStruct((half_n,), jnp.int64),
        ],
        grid=(num_blocks,),
        in_specs=[
            pl.BlockSpec((blk,), lambda i: (i,)),
            pl.BlockSpec((blk,), lambda i: (i,)),
        ],
        out_specs=[
            pl.BlockSpec((blk,), lambda i: (i,)),
            pl.BlockSpec((blk,), lambda i: (i,)),
        ],
        interpret=interpret,
    )
    return jax.jit(call_fn)


def pallas_mobius_transform(
    values: jax.Array,
    field: PrimeField = BABYBEAR,
    inverse: bool = False,
    interpret: bool | None = None,
) -> jax.Array:
    """Fast Möbius Transform (`inverse=False`) or Fast Zeta Transform (`inverse=True`) over {0,1}^k.

    Converts multilinear Lagrange hypercube evaluations `w : {0,1}^k -> F_p` (indexed MSB-first)
    into multilinear monomial coefficients `c : {0,1}^k -> F_p` satisfying:
        `~w(X_0, ..., X_{k-1}) = sum_{b in {0,1}^k} c_b * X_0^{b_0} ... X_{k-1}^{b_{k-1}}`
    in `O(N log N)` field additions/subtractions via staged Pallas butterfly kernels.
    """
    x = field.to_field(values).reshape(-1)
    n = x.shape[0]
    if n <= 1:
        return x
    if (n & (n - 1)) != 0:
        raise ValueError(f"Mobius transform length must be a power of 2, got {n}")

    half_n = n // 2
    blk = min(256, half_n)
    runner = _compiled_mobius_pallas(
        half_n, blk, field.modulus, inverse, use_pallas_interpret(interpret)
    )

    k = n.bit_length() - 1
    for s in range(k):
        m = 1 << s
        num_groups = n // (2 * m)
        grouped = x.reshape(num_groups, 2, m)
        u_flat = grouped[:, 0, :].reshape(half_n)
        v_flat = grouped[:, 1, :].reshape(half_n)
        u_out, v_out = runner(u_flat, v_flat)
        x = jnp.stack(
            [u_out.reshape(num_groups, m), v_out.reshape(num_groups, m)], axis=1
        ).reshape(n)

    return x
