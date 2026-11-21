"""Pallas kernels for finite-field vector and tiled matrix operations."""

from __future__ import annotations

from functools import lru_cache, partial
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from zkjax.field import DEFAULT_FIELD, PrimeField
from zkjax.pallas_kernels.common import (
    mod_reduce_in_kernel,
    pad_2d_to_blocks,
    pad_to_multiple,
    use_pallas_interpret,
)


def _field_binop_kernel(
    x_ref, y_ref, out_ref, *, op: str, modulus: int
) -> None:
    x = x_ref[...]
    y = y_ref[...]
    if op == "add":
        s = x + y
        out_ref[...] = jnp.where(s >= modulus, s - modulus, jnp.mod(s, modulus))
    elif op == "sub":
        d = x - y
        out_ref[...] = jnp.where(d < 0, d + modulus, jnp.mod(d, modulus))
    elif op == "mul":
        out_ref[...] = mod_reduce_in_kernel(x * y, modulus)
    else:
        raise ValueError(f"Unsupported op: {op}")


@lru_cache(maxsize=None)
def _compiled_binop_pallas(
    op: str, num_blocks: int, blk: int, modulus: int, interpret: bool
):
    kernel = partial(_field_binop_kernel, op=op, modulus=modulus)
    call_fn = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((num_blocks * blk,), jnp.int64),
        grid=(num_blocks,),
        in_specs=[
            pl.BlockSpec((blk,), lambda i: (i,)),
            pl.BlockSpec((blk,), lambda i: (i,)),
        ],
        out_specs=pl.BlockSpec((blk,), lambda i: (i,)),
        interpret=interpret,
    )
    return jax.jit(call_fn)


def _run_pallas_1d_binop(
    a: jax.Array,
    b: jax.Array,
    op: str,
    field: PrimeField = DEFAULT_FIELD,
    block_size: int = 256,
    interpret: bool | None = None,
) -> jax.Array:
    """Execute a 1D or N-D elementwise finite-field operation via cached `pallas_call`."""
    orig_shape = jnp.broadcast_shapes(a.shape, b.shape)
    a_flat = jnp.broadcast_to(jnp.asarray(a, dtype=jnp.int64), orig_shape).reshape(-1)
    b_flat = jnp.broadcast_to(jnp.asarray(b, dtype=jnp.int64), orig_shape).reshape(-1)

    blk = min(block_size, max(16, (a_flat.shape[0] + 15) // 16 * 16))
    a_pad, orig_len = pad_to_multiple(a_flat, blk, axis=0)
    b_pad, _ = pad_to_multiple(b_flat, blk, axis=0)

    num_blocks = a_pad.shape[0] // blk
    runner = _compiled_binop_pallas(
        op, num_blocks, blk, field.modulus, use_pallas_interpret(interpret)
    )
    out_pad = runner(a_pad, b_pad)
    return out_pad[:orig_len].reshape(orig_shape)


def pallas_field_add(
    a: jax.Array,
    b: jax.Array,
    field: PrimeField = DEFAULT_FIELD,
    block_size: int = 256,
    interpret: bool | None = None,
) -> jax.Array:
    """Modular addition `(a + b) mod p` executed as a tiled Pallas kernel."""
    return _run_pallas_1d_binop(a, b, "add", field=field, block_size=block_size, interpret=interpret)


def pallas_field_sub(
    a: jax.Array,
    b: jax.Array,
    field: PrimeField = DEFAULT_FIELD,
    block_size: int = 256,
    interpret: bool | None = None,
) -> jax.Array:
    """Modular subtraction `(a - b) mod p` executed as a tiled Pallas kernel."""
    return _run_pallas_1d_binop(a, b, "sub", field=field, block_size=block_size, interpret=interpret)


def pallas_field_mul(
    a: jax.Array,
    b: jax.Array,
    field: PrimeField = DEFAULT_FIELD,
    block_size: int = 256,
    interpret: bool | None = None,
) -> jax.Array:
    """Modular multiplication `(a * b) mod p` executed as a tiled Pallas kernel."""
    return _run_pallas_1d_binop(a, b, "mul", field=field, block_size=block_size, interpret=interpret)


def _field_fma_kernel(a_ref, b_ref, c_ref, out_ref, *, modulus: int) -> None:
    a = a_ref[...]
    b = b_ref[...]
    c = c_ref[...]
    prod = mod_reduce_in_kernel(a * b, modulus)
    s = prod + c
    out_ref[...] = jnp.where(s >= modulus, s - modulus, jnp.mod(s, modulus))


@lru_cache(maxsize=None)
def _compiled_fma_pallas(
    num_blocks: int, blk: int, modulus: int, interpret: bool
):
    kernel = partial(_field_fma_kernel, modulus=modulus)
    call_fn = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((num_blocks * blk,), jnp.int64),
        grid=(num_blocks,),
        in_specs=[
            pl.BlockSpec((blk,), lambda i: (i,)),
            pl.BlockSpec((blk,), lambda i: (i,)),
            pl.BlockSpec((blk,), lambda i: (i,)),
        ],
        out_specs=pl.BlockSpec((blk,), lambda i: (i,)),
        interpret=interpret,
    )
    return jax.jit(call_fn)


def pallas_field_fma(
    a: jax.Array,
    b: jax.Array,
    c: jax.Array,
    field: PrimeField = DEFAULT_FIELD,
    block_size: int = 256,
    interpret: bool | None = None,
) -> jax.Array:
    """Modular fused multiply-add `(a * b + c) mod p` via `pallas_call`."""
    orig_shape = jnp.broadcast_shapes(a.shape, b.shape, c.shape)
    a_flat = jnp.broadcast_to(jnp.asarray(a, dtype=jnp.int64), orig_shape).reshape(-1)
    b_flat = jnp.broadcast_to(jnp.asarray(b, dtype=jnp.int64), orig_shape).reshape(-1)
    c_flat = jnp.broadcast_to(jnp.asarray(c, dtype=jnp.int64), orig_shape).reshape(-1)

    blk = min(block_size, max(16, (a_flat.shape[0] + 15) // 16 * 16))
    a_pad, orig_len = pad_to_multiple(a_flat, blk, axis=0)
    b_pad, _ = pad_to_multiple(b_flat, blk, axis=0)
    c_pad, _ = pad_to_multiple(c_flat, blk, axis=0)

    num_blocks = a_pad.shape[0] // blk
    runner = _compiled_fma_pallas(
        num_blocks, blk, field.modulus, use_pallas_interpret(interpret)
    )
    out_pad = runner(a_pad, b_pad, c_pad)
    return out_pad[:orig_len].reshape(orig_shape)


def _matmul_mod_kernel(
    a_ref, b_ref, out_ref, *, modulus: int, k_tiles: int, bk: int
) -> None:
    """Tiled modular matrix multiplication kernel over F_p."""
    bm = out_ref.shape[0]
    bn = out_ref.shape[1]
    acc = jnp.zeros((bm, bn), dtype=jnp.int64)

    def body(kt: int, acc_val: jax.Array) -> jax.Array:
        k_start = kt * bk
        a_tile = a_ref[pl.dslice(0, bm), pl.dslice(k_start, bk)]
        b_tile = b_ref[pl.dslice(k_start, bk), pl.dslice(0, bn)]
        prods = mod_reduce_in_kernel(a_tile[:, :, None] * b_tile[None, :, :], modulus)
        tile_sum = mod_reduce_in_kernel(jnp.sum(prods, axis=1), modulus)
        return mod_reduce_in_kernel(acc_val + tile_sum, modulus)

    out_ref[...] = jax.lax.fori_loop(0, k_tiles, body, acc)


@lru_cache(maxsize=None)
def _compiled_matmul_pallas(
    m_pad: int,
    k_pad: int,
    n_pad: int,
    bm: int,
    bk: int,
    bn: int,
    modulus: int,
    interpret: bool,
):
    grid_m = m_pad // bm
    grid_n = n_pad // bn
    k_tiles = k_pad // bk
    kernel = partial(
        _matmul_mod_kernel,
        modulus=modulus,
        k_tiles=k_tiles,
        bk=bk,
    )
    call_fn = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((m_pad, n_pad), jnp.int64),
        grid=(grid_m, grid_n),
        in_specs=[
            pl.BlockSpec((bm, k_pad), lambda i, j: (i, 0)),
            pl.BlockSpec((k_pad, bn), lambda i, j: (0, j)),
        ],
        out_specs=pl.BlockSpec((bm, bn), lambda i, j: (i, j)),
        interpret=interpret,
    )
    return jax.jit(call_fn)


def pallas_matmul_mod(
    a: jax.Array,
    b: jax.Array,
    field: PrimeField = DEFAULT_FIELD,
    block_m: int = 16,
    block_n: int = 16,
    block_k: int = 16,
    interpret: bool | None = None,
) -> jax.Array:
    """Tiled matrix multiplication `C = (A @ B) mod p` via cached `pallas_call`."""
    a_is_1d = a.ndim == 1
    b_is_1d = b.ndim == 1
    a_2d = jnp.atleast_2d(field.to_field(a))
    b_2d = jnp.atleast_2d(field.to_field(b))
    if b_is_1d:
        b_2d = b_2d.T

    m_orig, k_orig = a_2d.shape
    k_b, n_orig = b_2d.shape
    if k_orig != k_b:
        raise ValueError(f"Incompatible matmul shapes: {a.shape} and {b.shape}")

    bm = min(block_m, max(4, m_orig))
    bn = min(block_n, max(4, n_orig))
    bk = min(block_k, max(4, k_orig))

    a_pad, _ = pad_2d_to_blocks(a_2d, bm, bk)
    b_pad, _ = pad_2d_to_blocks(b_2d, bk, bn)

    m_pad, k_pad = a_pad.shape
    _, n_pad = b_pad.shape

    runner = _compiled_matmul_pallas(
        m_pad, k_pad, n_pad, bm, bk, bn, field.modulus, use_pallas_interpret(interpret)
    )
    out_pad = runner(a_pad, b_pad)

    res = out_pad[:m_orig, :n_orig]
    if a_is_1d and b_is_1d:
        return res[0, 0]
    if a_is_1d:
        return res[0, :]
    if b_is_1d:
        return res[:, 0]
    return res
