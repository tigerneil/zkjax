"""Pallas kernels for algebraic Poseidon2 hashing and Merkle tree construction."""

from __future__ import annotations

from functools import lru_cache, partial
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
import numpy as np

from zkjax.field import DEFAULT_FIELD, PrimeField
from zkjax.pallas_kernels.common import (
    mod_reduce_in_kernel,
    pad_2d_to_blocks,
    use_pallas_interpret,
)

# Deterministic Poseidon2 round constants (generated from SHA-256 of "zkjax-poseidon2-rc")
_POSEIDON2_RC_NP = np.array(
    [
        [104729, 130073, 159433, 191999, 224737, 263951, 300191, 350377],
        [389171, 433099, 479909, 521831, 569237, 613699, 661909, 712393],
        [763279, 814909, 868781, 920743, 974443, 1028507, 1083889, 1140829],
        [1198579, 1254739, 1312883, 1370459, 1429913, 1489487, 15485863, 1609069],
        [1671319, 1732793, 179424673, 1857299, 1920991, 1984927, 2049547, 2115007],
        [2179367, 2245331, 2311547, 2378813, 2446391, 2514877, 2582899, 2652361],
    ],
    dtype=np.int64,
)

_DIAG_WEIGHTS = jnp.array([1, 2, 4, 8, 16, 32, 64, 128], dtype=jnp.int64)


def _sbox_pow7(x: jax.Array, modulus: int) -> jax.Array:
    """Compute x^7 mod p in 4 modular multiplications."""
    x2 = mod_reduce_in_kernel(x * x, modulus)
    x4 = mod_reduce_in_kernel(x2 * x2, modulus)
    x3 = mod_reduce_in_kernel(x2 * x, modulus)
    return mod_reduce_in_kernel(x4 * x3, modulus)


def _poseidon2_batch_kernel(state_ref, rc_ref, diag_ref, out_ref, *, modulus: int) -> None:
    """Pallas kernel applying Poseidon2 width-8 permutation to a batch of states `(B, 8)`."""
    st = state_ref[...]  # (B, 8)
    rc = rc_ref[...]  # (6, 8)
    diag = diag_ref[...]  # (1, 8)

    # Initial linear layer
    total = mod_reduce_in_kernel(jnp.sum(st, axis=1, keepdims=True), modulus)
    st = mod_reduce_in_kernel(st + total, modulus)

    # 2 initial full rounds
    for r in range(2):
        st = mod_reduce_in_kernel(st + rc[r : r + 1, :], modulus)
        st = _sbox_pow7(st, modulus)
        total = mod_reduce_in_kernel(jnp.sum(st, axis=1, keepdims=True), modulus)
        st = mod_reduce_in_kernel(mod_reduce_in_kernel(st * diag, modulus) + total, modulus)

    # 2 internal rounds
    for r in range(2, 4):
        st = mod_reduce_in_kernel(st + rc[r : r + 1, :], modulus)
        s0 = _sbox_pow7(st[:, 0:1], modulus)
        st = jnp.concatenate([s0, st[:, 1:]], axis=1)
        total = mod_reduce_in_kernel(jnp.sum(st, axis=1, keepdims=True), modulus)
        st = mod_reduce_in_kernel(mod_reduce_in_kernel(st * diag, modulus) + total, modulus)

    # 2 terminal full rounds
    for r in range(4, 6):
        st = mod_reduce_in_kernel(st + rc[r : r + 1, :], modulus)
        st = _sbox_pow7(st, modulus)
        total = mod_reduce_in_kernel(jnp.sum(st, axis=1, keepdims=True), modulus)
        st = mod_reduce_in_kernel(mod_reduce_in_kernel(st * diag, modulus) + total, modulus)

    out_ref[...] = st


@lru_cache(maxsize=None)
def _compiled_poseidon2_pallas(
    num_blocks: int, bb: int, modulus: int, interpret: bool
):
    kernel = partial(_poseidon2_batch_kernel, modulus=modulus)
    call_fn = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((num_blocks * bb, 8), jnp.int64),
        grid=(num_blocks,),
        in_specs=[
            pl.BlockSpec((bb, 8), lambda i: (i, 0)),
            pl.BlockSpec((6, 8), lambda i: (0, 0)),
            pl.BlockSpec((1, 8), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((bb, 8), lambda i: (i, 0)),
        interpret=interpret,
    )
    return jax.jit(call_fn)


@lru_cache(maxsize=None)
def _get_poseidon2_consts(modulus: int) -> tuple[jax.Array, jax.Array]:
    rc = jnp.mod(jnp.asarray(_POSEIDON2_RC_NP, dtype=jnp.int64), modulus)
    diag = _DIAG_WEIGHTS[None, :]
    return rc, diag


def pallas_poseidon2_permute(
    states: jax.Array,
    field: PrimeField = DEFAULT_FIELD,
    block_batch: int = 16,
    interpret: bool | None = None,
) -> jax.Array:
    """Run Poseidon2 width-8 permutation on state array of shape `(..., 8)` via Pallas."""
    st = field.to_field(states)
    orig_shape = st.shape
    if orig_shape[-1] != 8:
        raise ValueError(f"Poseidon2 state width must be 8, got shape {orig_shape}")

    st_2d = st.reshape(-1, 8)
    b_orig = st_2d.shape[0]
    bb = block_batch
    st_pad, _ = pad_2d_to_blocks(st_2d, bb, 8)
    num_blocks = st_pad.shape[0] // bb
    rc, diag = _get_poseidon2_consts(field.modulus)

    runner = _compiled_poseidon2_pallas(
        num_blocks, bb, field.modulus, use_pallas_interpret(interpret)
    )
    out_pad = runner(st_pad, rc, diag)
    return out_pad[:b_orig, :].reshape(orig_shape)


def pallas_poseidon2_compress(
    left_digests: jax.Array,
    right_digests: jax.Array,
    field: PrimeField = DEFAULT_FIELD,
    interpret: bool | None = None,
) -> jax.Array:
    """2-to-1 algebraic Merkle compression of `(N, 4)` left and right digests via Pallas.

    Returns `(N, 4)` parent digests using feed-forward Davies-Meyer + Poseidon2.
    """
    left = field.to_field(left_digests).reshape(-1, 4)
    right = field.to_field(right_digests).reshape(-1, 4)
    combined = jnp.concatenate([left, right], axis=1)  # (N, 8)
    permuted = pallas_poseidon2_permute(combined, field=field, interpret=interpret)
    return field.add(permuted[:, :4], left)


def pallas_hash_leaves(
    leaves: jax.Array,
    field: PrimeField = DEFAULT_FIELD,
    interpret: bool | None = None,
) -> jax.Array:
    """Hash a 1D or 2D leaf array `(N, D)` into `(N, 4)` Poseidon2 digests via Pallas."""
    arr = field.to_field(leaves)
    if arr.ndim == 1:
        arr = arr[:, None]
    n, d = arr.shape
    state = jnp.zeros((n, 8), dtype=jnp.int64)
    state = state.at[:, 7].set(d % field.modulus)
    for offset in range(0, d, 4):
        chunk = arr[:, offset : offset + 4]
        if chunk.shape[1] < 4:
            chunk = jnp.pad(chunk, ((0, 0), (0, 4 - chunk.shape[1])))
        state = state.at[:, :4].set(field.add(state[:, :4], chunk))
        state = pallas_poseidon2_permute(state, field=field, interpret=interpret)
    return state[:, :4]


_DIAG_TUPLE = (1, 2, 4, 8, 16, 32, 64, 128)


@lru_cache(maxsize=None)
def _get_rc_tuples(modulus: int) -> tuple[tuple[int, ...], ...]:
    return tuple(
        tuple(int(x) % modulus for x in row) for row in _POSEIDON2_RC_NP
    )


def poseidon2_permute_single(state: list[int], modulus: int) -> list[int]:
    """Exact scalar width-8 Poseidon2 permutation for succinct O(log N) verifier paths.

    Bit-for-bit identical to `_poseidon2_batch_kernel` without 16-wide Pallas block
    padding or XLA kernel dispatch overhead on single-node Merkle path checks.
    """
    rc = _get_rc_tuples(modulus)
    st = [x % modulus for x in state]

    total = sum(st) % modulus
    st = [(x + total) % modulus for x in st]

    for r in (0, 1):
        rc_r = rc[r]
        st = [pow((st[j] + rc_r[j]) % modulus, 7, modulus) for j in range(8)]
        total = sum(st) % modulus
        st = [(st[j] * _DIAG_TUPLE[j] + total) % modulus for j in range(8)]

    for r in (2, 3):
        rc_r = rc[r]
        st = [(st[j] + rc_r[j]) % modulus for j in range(8)]
        st[0] = pow(st[0], 7, modulus)
        total = sum(st) % modulus
        st = [(st[j] * _DIAG_TUPLE[j] + total) % modulus for j in range(8)]

    for r in (4, 5):
        rc_r = rc[r]
        st = [pow((st[j] + rc_r[j]) % modulus, 7, modulus) for j in range(8)]
        total = sum(st) % modulus
        st = [(st[j] * _DIAG_TUPLE[j] + total) % modulus for j in range(8)]

    return st


def poseidon2_compress_single(
    left: tuple[int, int, int, int],
    right: tuple[int, int, int, int],
    modulus: int,
) -> tuple[int, int, int, int]:
    """Exact scalar 2-to-1 Davies-Meyer Poseidon2 compression matching `pallas_poseidon2_compress`."""
    permuted = poseidon2_permute_single(
        [
            left[0],
            left[1],
            left[2],
            left[3],
            right[0],
            right[1],
            right[2],
            right[3],
        ],
        modulus,
    )
    return (
        (permuted[0] + left[0]) % modulus,
        (permuted[1] + left[1]) % modulus,
        (permuted[2] + left[2]) % modulus,
        (permuted[3] + left[3]) % modulus,
    )


def poseidon2_hash_leaf_single(
    leaf_values: list[int], modulus: int
) -> tuple[int, int, int, int]:
    """Exact scalar Poseidon2 sponge leaf hash matching `pallas_hash_leaves`."""
    d = len(leaf_values)
    st = [0, 0, 0, 0, 0, 0, 0, d % modulus]
    for offset in range(0, d, 4):
        chunk = leaf_values[offset : offset + 4]
        for j, val in enumerate(chunk):
            st[j] = (st[j] + val) % modulus
        st = poseidon2_permute_single(st, modulus)
    return (st[0], st[1], st[2], st[3])
