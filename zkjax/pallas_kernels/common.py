"""Portable Pallas execution helpers and grid/block configuration for zkjax."""

from __future__ import annotations

import math
from typing import Any
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl


def use_pallas_interpret(force_interpret: bool | None = None) -> bool:
    """Determine whether `pallas_call` should use `interpret=True`.

    On CPU or macOS Metal devices without Triton/Mosaic compilers, Pallas runs in
    `interpret=True` mode, executing the exact same grid/BlockSpec Ref semantics
    via JAX XLA lowering. On CUDA GPU (Triton) or Cloud TPU (Mosaic), native
    hardware kernels can run with `interpret=False`.
    """
    if force_interpret is not None:
        return force_interpret
    backend = jax.default_backend()
    return backend not in ("gpu", "tpu")


def next_power_of_two(n: int) -> int:
    """Return the smallest power of 2 >= max(1, n)."""
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def pad_to_multiple(arr: jax.Array, multiple: int, axis: int = 0) -> tuple[jax.Array, int]:
    """Pad `arr` along `axis` with zeros to a multiple of `multiple`.

    Returns `(padded_arr, original_length)`.
    """
    orig_len = arr.shape[axis]
    rem = orig_len % multiple
    if rem == 0 and orig_len > 0:
        return arr, orig_len
    pad_len = multiple - rem if orig_len > 0 else multiple
    pad_widths = [(0, 0)] * arr.ndim
    pad_widths[axis] = (0, pad_len)
    return jnp.pad(arr, pad_widths, mode="constant", constant_values=0), orig_len


def pad_2d_to_blocks(
    arr: jax.Array, block_r: int, block_c: int
) -> tuple[jax.Array, tuple[int, int]]:
    """Pad a 2D array to multiples of `(block_r, block_c)`."""
    r, c = arr.shape
    pad_r = (block_r - (r % block_r)) % block_r if r > 0 else block_r
    pad_c = (block_c - (c % block_c)) % block_c if c > 0 else block_c
    if pad_r == 0 and pad_c == 0:
        return arr, (r, c)
    return jnp.pad(arr, ((0, pad_r), (0, pad_c)), constant_values=0), (r, c)


def mod_reduce_in_kernel(x: jax.Array, modulus: int) -> jax.Array:
    """Modular reduction helper suitable for inside a Pallas kernel body."""
    if modulus == 2147483647:  # Mersenne-31 fast reduction
        x = jnp.where(x < 0, (x % modulus + modulus) % modulus, x)
        lo = x & 0x7FFFFFFF
        hi = x >> 31
        s = lo + hi
        s = (s & 0x7FFFFFFF) + (s >> 31)
        return jnp.where(s >= modulus, s - modulus, s)
    return jnp.mod(x, modulus)
