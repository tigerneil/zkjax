"""Algebraic Merkle Tree over F_p powered by Pallas Poseidon2 kernels."""

from __future__ import annotations

from dataclasses import dataclass
import jax
import jax.numpy as jnp
import numpy as np

from zkjax.field import DEFAULT_FIELD, PrimeField
from zkjax.pallas_kernels.common import next_power_of_two
from zkjax.pallas_kernels.hash_kernels import (
    pallas_hash_leaves,
    pallas_poseidon2_compress,
    poseidon2_compress_single,
    poseidon2_hash_leaf_single,
)


@dataclass(frozen=True)
class MerkleOpening:
    """Authentication path for a single leaf in a Poseidon2 Merkle tree."""

    index: int
    leaf_value: list[int]
    leaf_digest: tuple[int, int, int, int]
    siblings: list[tuple[int, int, int, int]]


class MerkleTree:
    """Complete binary Merkle tree built on Pallas Poseidon2 compression kernels.

    Supports optional per-leaf CSPRNG field salting (`zk_seed`) appending 4 random
    field elements (~124 bits of entropy over BabyBear/Mersenne31) to every leaf
    for statistical hiding against brute-force dictionary attacks on low-entropy leaves.
    """

    def __init__(
        self,
        leaves: jax.Array | np.ndarray,
        field: PrimeField = DEFAULT_FIELD,
        interpret: bool | None = None,
        zk_seed: int | None = None,
    ) -> None:
        self.field = field
        self.interpret = interpret
        self.zk_seed = zk_seed
        arr = field.to_field(leaves)
        if arr.ndim == 1:
            arr = arr[:, None]
        n_orig = arr.shape[0]
        n_pad = max(2, next_power_of_two(n_orig))
        if n_orig < n_pad:
            arr = jnp.pad(arr, ((0, n_pad - n_orig), (0, 0)))

        if zk_seed is not None:
            rng = np.random.default_rng(int(zk_seed) & ((1 << 63) - 1))
            salts = rng.integers(0, field.modulus, size=(n_pad, 4), dtype=np.int64)
            arr = jnp.concatenate([arr, jnp.asarray(salts, dtype=jnp.int64)], axis=1)

        self.leaves = arr  # (N, D) or (N, D + 4) when salted
        self.num_leaves = n_pad

        # Level 0: leaf digests (N, 4)
        cur_level = pallas_hash_leaves(arr, field=field, interpret=interpret)
        self.levels: list[np.ndarray] = [np.asarray(cur_level, dtype=np.int64)]

        # Build internal tree levels bottom-up using Pallas 2-to-1 compression
        while cur_level.shape[0] > 1:
            left = cur_level[0::2]
            right = cur_level[1::2]
            cur_level = pallas_poseidon2_compress(
                left, right, field=field, interpret=interpret
            )
            self.levels.append(np.asarray(cur_level, dtype=np.int64))

        root_arr = self.levels[-1][0]
        self.root: tuple[int, int, int, int] = (
            int(root_arr[0]),
            int(root_arr[1]),
            int(root_arr[2]),
            int(root_arr[3]),
        )

    def open(self, index: int) -> MerkleOpening:
        """Produce a Merkle authentication path for `index` in `[0, num_leaves - 1]`."""
        if not (0 <= index < self.num_leaves):
            raise IndexError(f"Leaf index {index} out of range [0, {self.num_leaves})")
        leaf_val = [int(x) for x in np.asarray(self.leaves[index])]
        leaf_dig = tuple(int(x) for x in self.levels[0][index])
        siblings: list[tuple[int, int, int, int]] = []
        idx = index
        for lvl in range(len(self.levels) - 1):
            sib_idx = idx ^ 1
            sib = self.levels[lvl][sib_idx]
            siblings.append((int(sib[0]), int(sib[1]), int(sib[2]), int(sib[3])))
            idx >>= 1
        return MerkleOpening(
            index=index,
            leaf_value=leaf_val,
            leaf_digest=leaf_dig,  # type: ignore[arg-type]
            siblings=siblings,
        )


def verify_merkle_opening(
    root: tuple[int, int, int, int],
    opening: MerkleOpening,
    field: PrimeField = DEFAULT_FIELD,
    interpret: bool | None = None,
) -> bool:
    """Verify a `MerkleOpening` against `root` using exact algebraic Poseidon2 compression."""
    del interpret
    p = field.modulus
    cur = poseidon2_hash_leaf_single(opening.leaf_value, p)
    if cur != opening.leaf_digest:
        return False

    idx = opening.index
    for sib in opening.siblings:
        if (idx & 1) == 0:
            cur = poseidon2_compress_single(cur, sib, p)
        else:
            cur = poseidon2_compress_single(sib, cur, p)
        idx >>= 1

    return cur == root
