"""Pallas kernels for Multilinear Extensions (MLE) and Sumcheck protocol rounds."""

from __future__ import annotations

from functools import lru_cache, partial
from typing import Sequence
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
import numpy as np

from zkjax.field import DEFAULT_FIELD, FP4, PrimeField, QuarticExtensionField
from zkjax.pallas_kernels.common import (
    mod_reduce_in_kernel,
    next_power_of_two,
    pad_2d_to_blocks,
    pad_to_multiple,
    use_pallas_interpret,
)


def _mle_fold_kernel(v0_ref, v1_ref, r_ref, out_ref, *, modulus: int) -> None:
    """Fold a multilinear table along its leading variable at challenge `r_ref[0]`."""
    v0 = v0_ref[...]
    v1 = v1_ref[...]
    r = r_ref[0]
    diff = jnp.where(v1 >= v0, v1 - v0, v1 - v0 + modulus)
    r_diff = mod_reduce_in_kernel(diff * r, modulus)
    s = v0 + r_diff
    out_ref[...] = jnp.where(s >= modulus, s - modulus, jnp.mod(s, modulus))


@lru_cache(maxsize=None)
def _compiled_mle_fold_pallas(
    num_blocks: int, blk: int, modulus: int, interpret: bool
):
    kernel = partial(_mle_fold_kernel, modulus=modulus)
    call_fn = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((num_blocks * blk,), jnp.int64),
        grid=(num_blocks,),
        in_specs=[
            pl.BlockSpec((blk,), lambda i: (i,)),
            pl.BlockSpec((blk,), lambda i: (i,)),
            pl.BlockSpec((1,), lambda i: (0,)),
        ],
        out_specs=pl.BlockSpec((blk,), lambda i: (i,)),
        interpret=interpret,
    )
    return jax.jit(call_fn)


def _run_mle_fold_pairs_fp(
    v0: jax.Array,
    v1: jax.Array,
    r: int,
    field: PrimeField,
    block_size: int = 256,
    interpret: bool | None = None,
) -> jax.Array:
    """Internal helper folding arbitrary-length `(v0, v1)` pairs via Pallas."""
    r_arr = jnp.array([int(r) % field.modulus], dtype=jnp.int64)
    blk = min(block_size, max(16, v0.shape[0]))
    v0_pad, orig_len = pad_to_multiple(v0, blk, axis=0)
    v1_pad, _ = pad_to_multiple(v1, blk, axis=0)
    num_blocks = v0_pad.shape[0] // blk
    runner = _compiled_mle_fold_pallas(
        num_blocks, blk, field.modulus, use_pallas_interpret(interpret)
    )
    return runner(v0_pad, v1_pad, r_arr)[:orig_len]


def pallas_mle_fold(
    table: jax.Array,
    r: int,
    field: PrimeField = DEFAULT_FIELD,
    block_size: int = 256,
    interpret: bool | None = None,
) -> jax.Array:
    """Fold multilinear evaluation table `table` of length 2^k to 2^(k-1) at `x_0 = r`."""
    arr = field.to_field(table).reshape(-1)
    n = arr.shape[0]
    if n < 2 or (n & (n - 1)) != 0:
        raise ValueError(f"MLE table length must be a power of 2 >= 2, got {n}")
    half = n // 2
    return _run_mle_fold_pairs_fp(
        arr[:half], arr[half:], r, field=field, block_size=block_size, interpret=interpret
    )


def _sumcheck_deg2_round_kernel(
    a0_ref, a1_ref, b0_ref, b1_ref, out_ref, *, modulus: int
) -> None:
    """Fused Pallas kernel computing degree-2 sumcheck evaluations at t in {0, 1, 2}."""
    a0 = a0_ref[...]
    a1 = a1_ref[...]
    b0 = b0_ref[...]
    b1 = b1_ref[...]

    y0 = mod_reduce_in_kernel(a0 * b0, modulus)
    y1 = mod_reduce_in_kernel(a1 * b1, modulus)
    a2 = jnp.mod(2 * a1 - a0 + modulus, modulus)
    b2 = jnp.mod(2 * b1 - b0 + modulus, modulus)
    y2 = mod_reduce_in_kernel(a2 * b2, modulus)

    out_ref[0, 0] = mod_reduce_in_kernel(jnp.sum(y0), modulus)
    out_ref[0, 1] = mod_reduce_in_kernel(jnp.sum(y1), modulus)
    out_ref[0, 2] = mod_reduce_in_kernel(jnp.sum(y2), modulus)


@lru_cache(maxsize=None)
def _compiled_sumcheck_deg2_pallas(
    num_blocks: int, blk: int, modulus: int, interpret: bool
):
    kernel = partial(_sumcheck_deg2_round_kernel, modulus=modulus)
    call_fn = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((num_blocks, 3), jnp.int64),
        grid=(num_blocks,),
        in_specs=[
            pl.BlockSpec((blk,), lambda i: (i,)),
            pl.BlockSpec((blk,), lambda i: (i,)),
            pl.BlockSpec((blk,), lambda i: (i,)),
            pl.BlockSpec((blk,), lambda i: (i,)),
        ],
        out_specs=pl.BlockSpec((1, 3), lambda i: (i, 0)),
        interpret=interpret,
    )
    return jax.jit(call_fn)


def pallas_sumcheck_deg2_round(
    a_table: jax.Array,
    b_table: jax.Array,
    field: PrimeField = DEFAULT_FIELD,
    block_size: int = 256,
    interpret: bool | None = None,
) -> jax.Array:
    """Compute univariate round evaluations `[S(0), S(1), S(2)]` for `sum_x A(x) * B(x)`."""
    a = field.to_field(a_table).reshape(-1)
    b = field.to_field(b_table).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f"Mismatched table shapes: {a.shape} vs {b.shape}")
    n = a.shape[0]
    half = n // 2
    a0, a1 = a[:half], a[half:]
    b0, b1 = b[:half], b[half:]

    blk = min(block_size, max(16, half))
    a0_pad, _ = pad_to_multiple(a0, blk, axis=0)
    a1_pad, _ = pad_to_multiple(a1, blk, axis=0)
    b0_pad, _ = pad_to_multiple(b0, blk, axis=0)
    b1_pad, _ = pad_to_multiple(b1, blk, axis=0)
    num_blocks = a0_pad.shape[0] // blk

    runner = _compiled_sumcheck_deg2_pallas(
        num_blocks, blk, field.modulus, use_pallas_interpret(interpret)
    )
    block_sums = runner(a0_pad, a1_pad, b0_pad, b1_pad)
    return jnp.mod(jnp.sum(block_sums, axis=0), field.modulus)


def _sumcheck_deg3_round_kernel(
    e0_ref, e1_ref, a0_ref, a1_ref, b0_ref, b1_ref, out_ref, *, modulus: int
) -> None:
    """Fused Pallas kernel computing degree-3 sumcheck evaluations at t in {0, 1, 2, 3}."""
    e0, e1 = e0_ref[...], e1_ref[...]
    a0, a1 = a0_ref[...], a1_ref[...]
    b0, b1 = b0_ref[...], b1_ref[...]

    y0 = mod_reduce_in_kernel(mod_reduce_in_kernel(e0 * a0, modulus) * b0, modulus)
    y1 = mod_reduce_in_kernel(mod_reduce_in_kernel(e1 * a1, modulus) * b1, modulus)

    e2 = jnp.mod(2 * e1 - e0 + modulus, modulus)
    a2 = jnp.mod(2 * a1 - a0 + modulus, modulus)
    b2 = jnp.mod(2 * b1 - b0 + modulus, modulus)
    y2 = mod_reduce_in_kernel(mod_reduce_in_kernel(e2 * a2, modulus) * b2, modulus)

    e3 = jnp.mod(3 * e1 - 2 * e0 + 2 * modulus, modulus)
    a3 = jnp.mod(3 * a1 - 2 * a0 + 2 * modulus, modulus)
    b3 = jnp.mod(3 * b1 - 2 * b0 + 2 * modulus, modulus)
    y3 = mod_reduce_in_kernel(mod_reduce_in_kernel(e3 * a3, modulus) * b3, modulus)

    out_ref[0, 0] = mod_reduce_in_kernel(jnp.sum(y0), modulus)
    out_ref[0, 1] = mod_reduce_in_kernel(jnp.sum(y1), modulus)
    out_ref[0, 2] = mod_reduce_in_kernel(jnp.sum(y2), modulus)
    out_ref[0, 3] = mod_reduce_in_kernel(jnp.sum(y3), modulus)


@lru_cache(maxsize=None)
def _compiled_sumcheck_deg3_pallas(
    num_blocks: int, blk: int, modulus: int, interpret: bool
):
    kernel = partial(_sumcheck_deg3_round_kernel, modulus=modulus)
    call_fn = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((num_blocks, 4), jnp.int64),
        grid=(num_blocks,),
        in_specs=[
            pl.BlockSpec((blk,), lambda i: (i,)),
            pl.BlockSpec((blk,), lambda i: (i,)),
            pl.BlockSpec((blk,), lambda i: (i,)),
            pl.BlockSpec((blk,), lambda i: (i,)),
            pl.BlockSpec((blk,), lambda i: (i,)),
            pl.BlockSpec((blk,), lambda i: (i,)),
        ],
        out_specs=pl.BlockSpec((1, 4), lambda i: (i, 0)),
        interpret=interpret,
    )
    return jax.jit(call_fn)


def pallas_sumcheck_deg3_round(
    e_table: jax.Array,
    a_table: jax.Array,
    b_table: jax.Array,
    field: PrimeField = DEFAULT_FIELD,
    block_size: int = 256,
    interpret: bool | None = None,
) -> jax.Array:
    """Compute univariate round evaluations `[S(0), S(1), S(2), S(3)]` for `sum_x E(x)*A(x)*B(x)`."""
    e = field.to_field(e_table).reshape(-1)
    a = field.to_field(a_table).reshape(-1)
    b = field.to_field(b_table).reshape(-1)
    n = e.shape[0]
    half = n // 2

    blk = min(block_size, max(16, half))
    e0_pad, _ = pad_to_multiple(e[:half], blk, axis=0)
    e1_pad, _ = pad_to_multiple(e[half:], blk, axis=0)
    a0_pad, _ = pad_to_multiple(a[:half], blk, axis=0)
    a1_pad, _ = pad_to_multiple(a[half:], blk, axis=0)
    b0_pad, _ = pad_to_multiple(b[:half], blk, axis=0)
    b1_pad, _ = pad_to_multiple(b[half:], blk, axis=0)
    num_blocks = e0_pad.shape[0] // blk

    runner = _compiled_sumcheck_deg3_pallas(
        num_blocks, blk, field.modulus, use_pallas_interpret(interpret)
    )
    block_sums = runner(e0_pad, e1_pad, a0_pad, a1_pad, b0_pad, b1_pad)
    return jnp.mod(jnp.sum(block_sums, axis=0), field.modulus)


def pad_to_hypercube(arr: jax.Array, field: PrimeField = DEFAULT_FIELD) -> tuple[jax.Array, int]:
    """Flatten and zero-pad an array to power-of-2 length 2^k (with k >= 1)."""
    flat = field.to_field(arr).reshape(-1)
    n = max(2, next_power_of_two(flat.shape[0]))
    if flat.shape[0] < n:
        flat = jnp.pad(flat, (0, n - flat.shape[0]))
    num_vars = n.bit_length() - 1
    return flat, num_vars


def evaluate_mle(
    table: jax.Array,
    point: jax.Array | list[int],
    field: PrimeField = DEFAULT_FIELD,
    interpret: bool | None = None,
) -> int:
    """Evaluate multilinear extension `~table(point)` by iteratively folding via Pallas."""
    padded, num_vars = pad_to_hypercube(table, field=field)
    pt = [int(x) % field.modulus for x in point]
    if len(pt) != num_vars:
        raise ValueError(f"Expected {num_vars} coordinates for table of size {padded.shape[0]}, got {len(pt)}")
    cur = padded
    for r in pt:
        cur = pallas_mle_fold(cur, r, field=field, interpret=interpret)
    return int(cur[0]) % field.modulus


def build_eq_table(
    point: jax.Array | list[int],
    field: PrimeField = DEFAULT_FIELD,
) -> jax.Array:
    """Build hypercube evaluation table of `eq(point, x) = prod_i (point_i x_i + (1 - point_i)(1 - x_i))`.

    Uses MSB-first indexing matching `pallas_mle_fold`.
    """
    pt = [int(r) % field.modulus for r in point]
    table = jnp.array([1], dtype=jnp.int64)
    for r in pt:
        one_minus_r = (1 - r) % field.modulus
        left = field.mul(table, one_minus_r)
        right = field.mul(table, r)
        table = jnp.stack([left, right], axis=1).reshape(-1)
    return table


def build_monomial_table(
    point: jax.Array | Sequence[int],
    field: PrimeField = DEFAULT_FIELD,
) -> jax.Array:
    """Build monomial basis table `prod_j z_j^{b_j}` over `{0,1}^k` (MSB-first)."""
    pt = [int(z) % field.modulus for z in point]
    table = jnp.array([1], dtype=jnp.int64)
    for z in pt:
        right = field.mul(table, z)
        table = jnp.stack([table, right], axis=1).reshape(-1)
    return table


# ==============================================================================
# Quartic Extension Field F_{p^4} Pallas Kernels & Helpers (~124-bit Soundness)
# ==============================================================================


def _qmul_in_kernel(
    a0: jax.Array,
    a1: jax.Array,
    b0: jax.Array,
    b1: jax.Array,
    modulus: int,
    non_residue: int,
) -> tuple[jax.Array, jax.Array]:
    p_a0b0 = mod_reduce_in_kernel(a0 * b0, modulus)
    p_a1b1 = mod_reduce_in_kernel(a1 * b1, modulus)
    c0 = mod_reduce_in_kernel(p_a0b0 + non_residue * p_a1b1, modulus)
    p_a0b1 = mod_reduce_in_kernel(a0 * b1, modulus)
    p_a1b0 = mod_reduce_in_kernel(a1 * b0, modulus)
    c1 = mod_reduce_in_kernel(p_a0b1 + p_a1b0, modulus)
    return c0, c1


def _fp4_mul_in_kernel(
    a: jax.Array, b: jax.Array, modulus: int, non_residue: int
) -> jax.Array:
    """Overflow-safe Karatsuba F_{p^4} multiplication inside a Pallas kernel body."""
    a0, a1, a2, a3 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    b0, b1, b2, b3 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    ac0, ac1 = _qmul_in_kernel(a0, a1, b0, b1, modulus, non_residue)
    bd0, bd1 = _qmul_in_kernel(a2, a3, b2, b3, modulus, non_residue)
    c0 = mod_reduce_in_kernel(ac0 + non_residue * bd1, modulus)
    c1 = mod_reduce_in_kernel(ac1 + bd0, modulus)
    s0 = mod_reduce_in_kernel(a0 + a2, modulus)
    s1 = mod_reduce_in_kernel(a1 + a3, modulus)
    t0 = mod_reduce_in_kernel(b0 + b2, modulus)
    t1 = mod_reduce_in_kernel(b1 + b3, modulus)
    m0, m1 = _qmul_in_kernel(s0, s1, t0, t1, modulus, non_residue)
    c2 = mod_reduce_in_kernel(m0 - ac0 - bd0 + 2 * modulus, modulus)
    c3 = mod_reduce_in_kernel(m1 - ac1 - bd1 + 2 * modulus, modulus)
    return jnp.stack([c0, c1, c2, c3], axis=-1)


def _mle_fold_fp4_kernel(
    v0_ref, v1_ref, r_ref, out_ref, *, modulus: int, non_residue: int
) -> None:
    """Fold an F_{p^4} multilinear table along its leading variable at challenge `r_ref`."""
    v0 = v0_ref[...]
    v1 = v1_ref[...]
    r = r_ref[...]
    diff = jnp.where(v1 >= v0, v1 - v0, v1 - v0 + modulus)
    r_diff = _fp4_mul_in_kernel(diff, r, modulus, non_residue)
    s = v0 + r_diff
    out_ref[...] = jnp.where(s >= modulus, s - modulus, mod_reduce_in_kernel(s, modulus))


@lru_cache(maxsize=None)
def _compiled_mle_fold_fp4_pallas(
    num_blocks: int, blk: int, modulus: int, non_residue: int, interpret: bool
):
    kernel = partial(_mle_fold_fp4_kernel, modulus=modulus, non_residue=non_residue)
    call_fn = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((num_blocks * blk, 4), jnp.int64),
        grid=(num_blocks,),
        in_specs=[
            pl.BlockSpec((blk, 4), lambda i: (i, 0)),
            pl.BlockSpec((blk, 4), lambda i: (i, 0)),
            pl.BlockSpec((1, 4), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((blk, 4), lambda i: (i, 0)),
        interpret=interpret,
    )
    return jax.jit(call_fn)


def _as_fp4_array(table: jax.Array, ext_field: QuarticExtensionField) -> jax.Array:
    arr = jnp.asarray(table, dtype=jnp.int64)
    if arr.ndim == 2 and arr.shape[-1] == 4:
        return ext_field.base.to_field(arr)
    return ext_field.embed_base(arr.reshape(-1))


def _run_mle_fold_pairs_fp4(
    v0: jax.Array,
    v1: jax.Array,
    r: FP4,
    ext_field: QuarticExtensionField,
    block_size: int = 256,
    interpret: bool | None = None,
) -> jax.Array:
    """Internal helper folding arbitrary-length `(v0, v1)` F_{p^4} pairs via Pallas."""
    modulus = ext_field.base.modulus
    r_arr = jnp.asarray([[int(c) % modulus for c in r]], dtype=jnp.int64)
    blk = min(block_size, max(16, v0.shape[0]))
    v0_pad, orig_len = pad_2d_to_blocks(v0, blk, 4)
    v1_pad, _ = pad_2d_to_blocks(v1, blk, 4)
    num_blocks = v0_pad.shape[0] // blk
    runner = _compiled_mle_fold_fp4_pallas(
        num_blocks,
        blk,
        modulus,
        ext_field.non_residue,
        use_pallas_interpret(interpret),
    )
    return runner(v0_pad, v1_pad, r_arr)[: orig_len[0], :]


def pallas_mle_fold_fp4(
    table: jax.Array,
    r: FP4,
    ext_field: QuarticExtensionField,
    block_size: int = 256,
    interpret: bool | None = None,
) -> jax.Array:
    """Fold F_p `(N,)` or F_{p^4} `(N, 4)` MLE table to `(N//2, 4)` at `r in F_{p^4}`."""
    t4 = _as_fp4_array(table, ext_field)
    n = t4.shape[0]
    if n < 2 or (n & (n - 1)) != 0:
        raise ValueError(f"MLE table length must be a power of 2 >= 2, got {n}")
    half = n // 2
    return _run_mle_fold_pairs_fp4(
        t4[:half],
        t4[half:],
        r,
        ext_field=ext_field,
        block_size=block_size,
        interpret=interpret,
    )


def _sumcheck_deg2_round_fp4_kernel(
    a0_ref, a1_ref, b0_ref, b1_ref, out_ref, *, modulus: int, non_residue: int
) -> None:
    """Fused Pallas kernel for deg-2 Sumcheck evaluations at t in {0, 1, 2} over F_{p^4}."""
    a0, a1 = a0_ref[...], a1_ref[...]
    b0, b1 = b0_ref[...], b1_ref[...]

    y0 = _fp4_mul_in_kernel(a0, b0, modulus, non_residue)
    y1 = _fp4_mul_in_kernel(a1, b1, modulus, non_residue)
    a2 = mod_reduce_in_kernel(2 * a1 - a0 + modulus, modulus)
    b2 = mod_reduce_in_kernel(2 * b1 - b0 + modulus, modulus)
    y2 = _fp4_mul_in_kernel(a2, b2, modulus, non_residue)

    s0 = mod_reduce_in_kernel(jnp.sum(y0, axis=0), modulus)
    s1 = mod_reduce_in_kernel(jnp.sum(y1, axis=0), modulus)
    s2 = mod_reduce_in_kernel(jnp.sum(y2, axis=0), modulus)
    out_ref[0, :] = jnp.concatenate([s0, s1, s2], axis=0)


@lru_cache(maxsize=None)
def _compiled_sumcheck_deg2_fp4_pallas(
    num_blocks: int, blk: int, modulus: int, non_residue: int, interpret: bool
):
    kernel = partial(
        _sumcheck_deg2_round_fp4_kernel, modulus=modulus, non_residue=non_residue
    )
    call_fn = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((num_blocks, 12), jnp.int64),
        grid=(num_blocks,),
        in_specs=[
            pl.BlockSpec((blk, 4), lambda i: (i, 0)),
            pl.BlockSpec((blk, 4), lambda i: (i, 0)),
            pl.BlockSpec((blk, 4), lambda i: (i, 0)),
            pl.BlockSpec((blk, 4), lambda i: (i, 0)),
        ],
        out_specs=pl.BlockSpec((1, 12), lambda i: (i, 0)),
        interpret=interpret,
    )
    return jax.jit(call_fn)


def pallas_sumcheck_deg2_round_fp4(
    a_table: jax.Array,
    b_table: jax.Array,
    ext_field: QuarticExtensionField,
    block_size: int = 256,
    interpret: bool | None = None,
) -> jax.Array:
    """Compute univariate `[S(0), S(1), S(2)]` of shape `(3, 4)` in F_{p^4}."""
    modulus = ext_field.base.modulus
    a = _as_fp4_array(a_table, ext_field)
    b = _as_fp4_array(b_table, ext_field)
    if a.shape != b.shape:
        raise ValueError(f"Mismatched F_{{p^4}} table shapes: {a.shape} vs {b.shape}")
    half = a.shape[0] // 2
    blk = min(block_size, max(16, half))
    a0_pad, _ = pad_2d_to_blocks(a[:half], blk, 4)
    a1_pad, _ = pad_2d_to_blocks(a[half:], blk, 4)
    b0_pad, _ = pad_2d_to_blocks(b[:half], blk, 4)
    b1_pad, _ = pad_2d_to_blocks(b[half:], blk, 4)
    num_blocks = a0_pad.shape[0] // blk

    runner = _compiled_sumcheck_deg2_fp4_pallas(
        num_blocks,
        blk,
        modulus,
        ext_field.non_residue,
        use_pallas_interpret(interpret),
    )
    raw = runner(a0_pad, a1_pad, b0_pad, b1_pad)  # (num_blocks, 12)
    return jnp.mod(jnp.sum(raw.reshape(num_blocks, 3, 4), axis=0), modulus)


def _sumcheck_deg3_round_fp4_kernel(
    e0_ref,
    e1_ref,
    a0_ref,
    a1_ref,
    b0_ref,
    b1_ref,
    out_ref,
    *,
    modulus: int,
    non_residue: int,
) -> None:
    """Fused Pallas kernel for deg-3 Sumcheck evaluations at t in {0, 1, 2, 3} over F_{p^4}."""
    e0, e1 = e0_ref[...], e1_ref[...]
    a0, a1 = a0_ref[...], a1_ref[...]
    b0, b1 = b0_ref[...], b1_ref[...]

    y0 = _fp4_mul_in_kernel(
        _fp4_mul_in_kernel(e0, a0, modulus, non_residue), b0, modulus, non_residue
    )
    y1 = _fp4_mul_in_kernel(
        _fp4_mul_in_kernel(e1, a1, modulus, non_residue), b1, modulus, non_residue
    )

    e2 = mod_reduce_in_kernel(2 * e1 - e0 + modulus, modulus)
    a2 = mod_reduce_in_kernel(2 * a1 - a0 + modulus, modulus)
    b2 = mod_reduce_in_kernel(2 * b1 - b0 + modulus, modulus)
    y2 = _fp4_mul_in_kernel(
        _fp4_mul_in_kernel(e2, a2, modulus, non_residue), b2, modulus, non_residue
    )

    e3 = mod_reduce_in_kernel(3 * e1 - 2 * e0 + 2 * modulus, modulus)
    a3 = mod_reduce_in_kernel(3 * a1 - 2 * a0 + 2 * modulus, modulus)
    b3 = mod_reduce_in_kernel(3 * b1 - 2 * b0 + 2 * modulus, modulus)
    y3 = _fp4_mul_in_kernel(
        _fp4_mul_in_kernel(e3, a3, modulus, non_residue), b3, modulus, non_residue
    )

    s0 = mod_reduce_in_kernel(jnp.sum(y0, axis=0), modulus)
    s1 = mod_reduce_in_kernel(jnp.sum(y1, axis=0), modulus)
    s2 = mod_reduce_in_kernel(jnp.sum(y2, axis=0), modulus)
    s3 = mod_reduce_in_kernel(jnp.sum(y3, axis=0), modulus)
    out_ref[0, :] = jnp.concatenate([s0, s1, s2, s3], axis=0)


@lru_cache(maxsize=None)
def _compiled_sumcheck_deg3_fp4_pallas(
    num_blocks: int, blk: int, modulus: int, non_residue: int, interpret: bool
):
    kernel = partial(
        _sumcheck_deg3_round_fp4_kernel, modulus=modulus, non_residue=non_residue
    )
    call_fn = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((num_blocks, 16), jnp.int64),
        grid=(num_blocks,),
        in_specs=[
            pl.BlockSpec((blk, 4), lambda i: (i, 0)),
            pl.BlockSpec((blk, 4), lambda i: (i, 0)),
            pl.BlockSpec((blk, 4), lambda i: (i, 0)),
            pl.BlockSpec((blk, 4), lambda i: (i, 0)),
            pl.BlockSpec((blk, 4), lambda i: (i, 0)),
            pl.BlockSpec((blk, 4), lambda i: (i, 0)),
        ],
        out_specs=pl.BlockSpec((1, 16), lambda i: (i, 0)),
        interpret=interpret,
    )
    return jax.jit(call_fn)


def pallas_sumcheck_deg3_round_fp4(
    e_table: jax.Array,
    a_table: jax.Array,
    b_table: jax.Array,
    ext_field: QuarticExtensionField,
    block_size: int = 256,
    interpret: bool | None = None,
) -> jax.Array:
    """Compute univariate `[S(0), S(1), S(2), S(3)]` of shape `(4, 4)` in F_{p^4}."""
    modulus = ext_field.base.modulus
    e = _as_fp4_array(e_table, ext_field)
    a = _as_fp4_array(a_table, ext_field)
    b = _as_fp4_array(b_table, ext_field)
    half = e.shape[0] // 2
    blk = min(block_size, max(16, half))

    e0_pad, _ = pad_2d_to_blocks(e[:half], blk, 4)
    e1_pad, _ = pad_2d_to_blocks(e[half:], blk, 4)
    a0_pad, _ = pad_2d_to_blocks(a[:half], blk, 4)
    a1_pad, _ = pad_2d_to_blocks(a[half:], blk, 4)
    b0_pad, _ = pad_2d_to_blocks(b[:half], blk, 4)
    b1_pad, _ = pad_2d_to_blocks(b[half:], blk, 4)
    num_blocks = e0_pad.shape[0] // blk

    runner = _compiled_sumcheck_deg3_fp4_pallas(
        num_blocks,
        blk,
        modulus,
        ext_field.non_residue,
        use_pallas_interpret(interpret),
    )
    raw = runner(e0_pad, e1_pad, a0_pad, a1_pad, b0_pad, b1_pad)  # (num_blocks, 16)
    return jnp.mod(jnp.sum(raw.reshape(num_blocks, 4, 4), axis=0), modulus)


def evaluate_mle_fp4(
    table: jax.Array,
    point: Sequence[FP4],
    ext_field: QuarticExtensionField,
    interpret: bool | None = None,
) -> FP4:
    """Evaluate MLE `~table(point)` over F_{p^4} by iteratively folding via Pallas."""
    modulus = ext_field.base.modulus
    padded_base, num_vars = pad_to_hypercube(table, field=ext_field.base)
    if len(point) != num_vars:
        raise ValueError(
            f"Expected {num_vars} coordinates for table of size {padded_base.shape[0]}, got {len(point)}"
        )
    cur = ext_field.embed_base(padded_base)
    for r in point:
        cur = pallas_mle_fold_fp4(cur, r, ext_field=ext_field, interpret=interpret)
    row = cur[0]
    return (
        int(row[0]) % modulus,
        int(row[1]) % modulus,
        int(row[2]) % modulus,
        int(row[3]) % modulus,
    )


def evaluate_mle_scalar(
    table: jax.Array | np.ndarray | Sequence[int],
    point: Sequence[int],
    field: PrimeField = DEFAULT_FIELD,
) -> int:
    """Fast pure-Python MLE evaluator over F_p (ideal for succinct verifier checks)."""
    p = field.modulus
    arr = [int(x) % p for x in np.asarray(table, dtype=np.int64).reshape(-1)]
    n = max(2, next_power_of_two(len(arr)))
    if len(arr) < n:
        arr.extend([0] * (n - len(arr)))
    cur = arr
    for r in point:
        rv = int(r) % p
        half = len(cur) // 2
        cur = [
            (cur[i] + rv * ((cur[i + half] - cur[i]) % p)) % p for i in range(half)
        ]
    return cur[0] % p


def evaluate_mle_scalar_fp4(
    table: jax.Array | np.ndarray | Sequence[int],
    point: Sequence[FP4],
    ext_field: QuarticExtensionField,
) -> FP4:
    """Fast pure-Python MLE evaluator over F_{p^4} for succinct verifier checks."""
    p = ext_field.base.modulus
    arr = [int(x) % p for x in np.asarray(table, dtype=np.int64).reshape(-1)]
    n = max(2, next_power_of_two(len(arr)))
    if len(arr) < n:
        arr.extend([0] * (n - len(arr)))
    if not point:
        return ext_field.scalar_embed(arr[0])

    # Round 0 folds base-field values directly into F_{p^4} (fast base*FP4 scalar mul)
    r0 = tuple(int(c) % p for c in point[0])
    half = len(arr) // 2
    cur: list[FP4] = []
    for i in range(half):
        v0 = arr[i]
        diff = (arr[i + half] - v0) % p
        prod = ((r0[0] * diff) % p, (r0[1] * diff) % p, (r0[2] * diff) % p, (r0[3] * diff) % p)
        cur.append(((v0 + prod[0]) % p, prod[1], prod[2], prod[3]))

    for r in point[1:]:
        rv = (r[0] % p, r[1] % p, r[2] % p, r[3] % p)
        half = len(cur) // 2
        nxt: list[FP4] = []
        for i in range(half):
            c0 = cur[i]
            c1 = cur[i + half]
            diff = ext_field.scalar_sub(c1, c0)
            nxt.append(ext_field.scalar_add(c0, ext_field.scalar_mul(rv, diff)))
        cur = nxt
    return cur[0]


def build_eq_table_fp4(
    point: Sequence[FP4],
    ext_field: QuarticExtensionField,
) -> jax.Array:
    """Build `(2^k, 4)` MSB-first equality polynomial table `eq(point, x)` over F_{p^4}."""
    modulus = ext_field.base.modulus
    table = jnp.array([[1, 0, 0, 0]], dtype=jnp.int64)
    one = jnp.array([1, 0, 0, 0], dtype=jnp.int64)
    for r in point:
        r_vec = jnp.asarray([int(c) % modulus for c in r], dtype=jnp.int64)
        one_minus_r = ext_field.sub(one, r_vec)
        left = ext_field.mul(table, one_minus_r[None, :])
        right = ext_field.mul(table, r_vec[None, :])
        table = jnp.stack([left, right], axis=1).reshape(-1, 4)
    return table


def build_monomial_table_fp4(
    point: Sequence[FP4],
    ext_field: QuarticExtensionField,
) -> jax.Array:
    """Build `(2^k, 4)` MSB-first monomial basis `prod_j z_j^{b_j}` over F_{p^4}."""
    modulus = ext_field.base.modulus
    table = jnp.array([[1, 0, 0, 0]], dtype=jnp.int64)
    for z in point:
        z_vec = jnp.asarray([int(c) % modulus for c in z], dtype=jnp.int64)
        right = ext_field.mul(table, z_vec[None, :])
        table = jnp.stack([table, right], axis=1).reshape(-1, 4)
    return table


def pallas_batch_mle_fold(
    batch_mat: jax.Array,
    r: int,
    field: PrimeField = DEFAULT_FIELD,
    block_size: int = 256,
    interpret: bool | None = None,
) -> jax.Array:
    """Fold `(U, N)` batch of base-field tables along trailing leading-bit to `(U, N//2)`."""
    u_dim, n = batch_mat.shape
    half = n // 2
    b0 = batch_mat[:, :half].reshape(u_dim * half)
    b1 = batch_mat[:, half:].reshape(u_dim * half)
    return _run_mle_fold_pairs_fp(
        b0, b1, r, field=field, block_size=block_size, interpret=interpret
    ).reshape(u_dim, half)


def pallas_batch_mle_fold_fp4(
    batch_mat: jax.Array,
    r: FP4,
    ext_field: QuarticExtensionField,
    block_size: int = 256,
    interpret: bool | None = None,
) -> jax.Array:
    """Fold `(U, N, 4)` batch of F_{p^4} tables along leading bit to `(U, N//2, 4)`."""
    u_dim, n, _ = batch_mat.shape
    half = n // 2
    b0 = batch_mat[:, :half, :].reshape(u_dim * half, 4)
    b1 = batch_mat[:, half:, :].reshape(u_dim * half, 4)
    return _run_mle_fold_pairs_fp4(
        b0, b1, r, ext_field=ext_field, block_size=block_size, interpret=interpret
    ).reshape(u_dim, half, 4)


def batch_sumcheck_deg2_round_fp(
    e_batch: jax.Array,
    p_batch: jax.Array,
    field: PrimeField = DEFAULT_FIELD,
    block_size: int = 256,
    interpret: bool | None = None,
) -> jax.Array:
    """Compute `[S(0), S(1), S(2)]` over F_p for `sum_u sum_x E_u(x) * P_u(x)` via Pallas."""
    u_dim, n = e_batch.shape
    half = n // 2
    e0 = e_batch[:, :half].reshape(u_dim * half)
    e1 = e_batch[:, half:].reshape(u_dim * half)
    p0 = p_batch[:, :half].reshape(u_dim * half)
    p1 = p_batch[:, half:].reshape(u_dim * half)
    flat_e = jnp.concatenate([e0, e1], axis=0)
    flat_p = jnp.concatenate([p0, p1], axis=0)
    return pallas_sumcheck_deg2_round(
        flat_e, flat_p, field=field, block_size=block_size, interpret=interpret
    )


def batch_sumcheck_deg2_round_fp4(
    e_batch: jax.Array,
    p_batch: jax.Array,
    ext_field: QuarticExtensionField,
    block_size: int = 256,
    interpret: bool | None = None,
) -> jax.Array:
    """Compute `[S(0), S(1), S(2)]` `(3, 4)` over F_{p^4} for `sum_u sum_x E_u(x) * P_u(x)`."""
    u_dim, n, _ = e_batch.shape
    half = n // 2
    e0 = e_batch[:, :half, :].reshape(u_dim * half, 4)
    e1 = e_batch[:, half:, :].reshape(u_dim * half, 4)
    p0 = p_batch[:, :half, :].reshape(u_dim * half, 4)
    p1 = p_batch[:, half:, :].reshape(u_dim * half, 4)
    flat_e = jnp.concatenate([e0, e1], axis=0)
    flat_p = jnp.concatenate([p0, p1], axis=0)
    return pallas_sumcheck_deg2_round_fp4(
        flat_e, flat_p, ext_field=ext_field, block_size=block_size, interpret=interpret
    )
