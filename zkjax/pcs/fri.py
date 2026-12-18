"""FRI, Interleaved Monomial-Basis BaseFold, ZK Blinding, and Batched Column-Packed PCS."""

from __future__ import annotations

from dataclasses import dataclass, field as dc_field
from functools import lru_cache
import hashlib
from typing import Sequence
import jax
import jax.numpy as jnp
import numpy as np

from zkjax.fiat_shamir import FiatShamirTranscript
from zkjax.field import BABYBEAR, FP4, PrimeField, QuarticExtensionField
from zkjax.pallas_kernels.common import next_power_of_two
from zkjax.pallas_kernels.ntt_kernels import pallas_coset_lde, pallas_mobius_transform
from zkjax.pallas_kernels.sumcheck_kernels import (
    batch_sumcheck_deg2_round_fp,
    batch_sumcheck_deg2_round_fp4,
    build_eq_table,
    build_eq_table_fp4,
    build_monomial_table,
    build_monomial_table_fp4,
    pad_to_hypercube,
    pallas_batch_mle_fold,
    pallas_batch_mle_fold_fp4,
    pallas_mle_fold,
    pallas_mle_fold_fp4,
    pallas_sumcheck_deg2_round,
    pallas_sumcheck_deg2_round_fp4,
)
from zkjax.pcs.merkle import MerkleOpening, MerkleTree, verify_merkle_opening


def _derive_child_seed(zk_seed: int | None, tag: str, step: int) -> int | None:
    """Derive an independent deterministic 63-bit salt seed for child folding trees."""
    if zk_seed is None:
        return None
    h = hashlib.blake2b(digest_size=8)
    h.update(f"zkjax-salt|{zk_seed}|{tag}|{step}".encode("utf-8"))
    return int.from_bytes(h.digest(), "little") & ((1 << 63) - 1)


def compute_zk_mask_vars(data_num_vars: int, num_queries: int) -> int:
    """Smallest `b >= 1` masking variables such that `2^(k + b) - 2^k >= 2 * num_queries`.

    Guarantees information-theoretic 2Q-query witness hiding on Vandermonde coset openings.
    """
    n_data = 1 << data_num_vars
    target = max(1, 2 * num_queries)
    b = 1
    while (n_data * ((1 << b) - 1)) < target:
        b += 1
    return b


def _apply_zk_blinding(
    table: jax.Array,
    data_num_vars: int,
    zk_seed: int,
    num_queries: int,
    field: PrimeField,
    seed_tag: str = "zk_blind",
) -> tuple[jax.Array, int]:
    """Pad `2^k` Lagrange table to `2^(k + b)` with `2^(k + b) - 2^k >= 2Q` random masks."""
    b = compute_zk_mask_vars(data_num_vars, num_queries)
    n_data = 1 << data_num_vars
    n_total = 1 << (data_num_vars + b)
    mask_seed = _derive_child_seed(zk_seed, seed_tag, data_num_vars)
    rng = np.random.default_rng(int(mask_seed) & ((1 << 63) - 1))
    masks = rng.integers(0, field.modulus, size=(n_total - n_data,), dtype=np.int64)
    blinded = jnp.concatenate([table, jnp.asarray(masks, dtype=jnp.int64)], axis=0)
    return blinded, b


@dataclass(frozen=True)
class FRICommitment:
    """Commitment to a Reed-Solomon LDE codeword over a multiplicative coset."""

    lde_root: tuple[int, int, int, int]
    degree_bound: int
    blowup_factor: int
    domain_size: int


@dataclass(frozen=True)
class FRIQueryRound:
    """Single round opening within a FRI query trace."""

    pair_opening: MerkleOpening


@dataclass(frozen=True)
class FRIQueryTrace:
    """Full multi-round opening trace for one Fiat-Shamir query index."""

    initial_pair_index: int
    rounds: list[FRIQueryRound]


@dataclass(frozen=True)
class FRIProof:
    """Non-interactive FRI low-degree proximity proof."""

    layer_roots: list[tuple[int, int, int, int]]
    final_constant: int
    query_traces: list[FRIQueryTrace]
    degree_bound: int
    blowup_factor: int


def _build_antipodal_tree(
    evals: jax.Array,
    field: PrimeField,
    interpret: bool | None = None,
    zk_seed: int | None = None,
) -> MerkleTree:
    """Pair antipodal evaluations `(f(x_i), f(-x_i))` into a Merkle tree."""
    n = evals.shape[0]
    half = n // 2
    if evals.ndim == 2 and evals.shape[1] == 4:
        pairs = jnp.concatenate([evals[:half], evals[half:]], axis=1)  # (N/2, 8)
    else:
        pairs = jnp.stack([evals[:half], evals[half:]], axis=1)  # (N/2, 2)
    return MerkleTree(pairs, field=field, interpret=interpret, zk_seed=zk_seed)


@lru_cache(maxsize=None)
def _cached_two_x_inv(n: int, coset_gen: int, field: PrimeField) -> np.ndarray:
    """Cache `(2 * x_i)^{-1} mod p` for `x_i = coset_gen * omega_n^i`, `i in [0, n/2)`."""
    half = n // 2
    omega_n = field.root_of_unity(n)
    x_np = np.empty(half, dtype=np.int64)
    cur = coset_gen % field.modulus
    for i in range(half):
        x_np[i] = cur
        cur = (cur * omega_n) % field.modulus
    two_x = jnp.mod(2 * jnp.asarray(x_np, dtype=jnp.int64), field.modulus)
    return np.asarray(field.inv(two_x), dtype=np.int64)


def _fold_fri_codeword(
    evals: jax.Array,
    alpha: int,
    coset_gen: int,
    field: PrimeField,
) -> jax.Array:
    """Standard FRI codeword fold `f_even + alpha * f_odd` over F_p."""
    n = evals.shape[0]
    half = n // 2
    f_plus = evals[:half]
    f_minus = evals[half:]

    inv_2 = pow(2, field.modulus - 2, field.modulus)
    f_even = field.mul(field.add(f_plus, f_minus), inv_2)
    two_x_inv = jnp.asarray(
        _cached_two_x_inv(n, coset_gen % field.modulus, field), dtype=jnp.int64
    )
    f_odd = field.mul(field.sub(f_plus, f_minus), two_x_inv)
    return field.add(f_even, field.mul(alpha % field.modulus, f_odd))


def _barycentric_fold_codeword_fp(
    evals: jax.Array,
    alpha: int,
    coset_gen: int,
    field: PrimeField,
) -> jax.Array:
    """Barycentric BaseFold codeword fold `(1 - alpha) * f_even + alpha * f_odd` over F_p."""
    n = evals.shape[0]
    half = n // 2
    f_plus = evals[:half]
    f_minus = evals[half:]

    inv_2 = pow(2, field.modulus - 2, field.modulus)
    f_even = field.mul(field.add(f_plus, f_minus), inv_2)
    two_x_inv = jnp.asarray(
        _cached_two_x_inv(n, coset_gen % field.modulus, field), dtype=jnp.int64
    )
    f_odd = field.mul(field.sub(f_plus, f_minus), two_x_inv)
    diff = field.sub(f_odd, f_even)
    return field.add(f_even, field.mul(diff, alpha % field.modulus))


def _barycentric_fold_codeword_fp4(
    evals: jax.Array,
    alpha: FP4,
    coset_gen: int,
    ext_field: QuarticExtensionField,
) -> jax.Array:
    """Barycentric BaseFold codeword fold `(1 - alpha) * f_even + alpha * f_odd` over F_{p^4}."""
    base = ext_field.base
    n = evals.shape[0]
    half = n // 2
    inv_2 = pow(2, base.modulus - 2, base.modulus)
    two_x_inv = jnp.asarray(
        _cached_two_x_inv(n, coset_gen % base.modulus, base), dtype=jnp.int64
    )
    alpha_arr = jnp.asarray(
        [int(c) % base.modulus for c in alpha], dtype=jnp.int64
    )

    if evals.ndim == 1:
        f_plus = evals[:half]
        f_minus = evals[half:]
        f_even_b = base.mul(base.add(f_plus, f_minus), inv_2)
        f_odd_b = base.mul(base.sub(f_plus, f_minus), two_x_inv)
        diff_b = base.sub(f_odd_b, f_even_b)
        scaled = ext_field.mul_base(alpha_arr[None, :], diff_b)
        return ext_field.add(ext_field.embed_base(f_even_b), scaled)

    f_plus = evals[:half]
    f_minus = evals[half:]
    f_even = ext_field.mul_base(ext_field.add(f_plus, f_minus), inv_2)
    f_odd = ext_field.mul_base(ext_field.sub(f_plus, f_minus), two_x_inv)
    diff = ext_field.sub(f_odd, f_even)
    return ext_field.add(f_even, ext_field.mul(diff, alpha_arr[None, :]))


def fri_commit(
    coeffs_or_evals: jax.Array,
    blowup_factor: int = 4,
    from_evals: bool = True,
    field: PrimeField = BABYBEAR,
    interpret: bool | None = None,
    zk_seed: int | None = None,
) -> tuple[FRICommitment, MerkleTree, jax.Array]:
    """Commit to a polynomial (given by evaluations or coefficients) via Pallas Coset LDE."""
    arr = field.to_field(coeffs_or_evals).reshape(-1)
    deg_bound = max(2, next_power_of_two(arr.shape[0]))
    if arr.shape[0] < deg_bound:
        arr = jnp.pad(arr, (0, deg_bound - arr.shape[0]))

    lde_evals, _ = pallas_coset_lde(
        arr,
        blowup_factor=blowup_factor,
        from_evals=from_evals,
        field=field,
        interpret=interpret,
    )
    tree = _build_antipodal_tree(
        lde_evals, field=field, interpret=interpret, zk_seed=zk_seed
    )
    commitment = FRICommitment(
        lde_root=tree.root,
        degree_bound=deg_bound,
        blowup_factor=blowup_factor,
        domain_size=lde_evals.shape[0],
    )
    return commitment, tree, lde_evals


def fri_prove(
    commitment: FRICommitment,
    initial_tree: MerkleTree,
    initial_lde: jax.Array,
    transcript: FiatShamirTranscript,
    num_queries: int = 6,
    field: PrimeField = BABYBEAR,
    interpret: bool | None = None,
    zk_seed: int | None = None,
) -> FRIProof:
    """Generate a non-interactive FRI proximity proof for a committed LDE codeword."""
    num_rounds = commitment.degree_bound.bit_length() - 1
    trees: list[MerkleTree] = [initial_tree]
    layer_roots: list[tuple[int, int, int, int]] = [commitment.lde_root]

    transcript.absorb_ints("fri_layer_0_root", commitment.lde_root)
    cur_evals = initial_lde
    cur_coset_gen = field.generator
    seed_root = zk_seed if zk_seed is not None else initial_tree.zk_seed

    for r in range(num_rounds):
        alpha = transcript.squeeze_challenge(f"fri_alpha_{r}")
        cur_evals = _fold_fri_codeword(cur_evals, alpha, cur_coset_gen, field)
        cur_coset_gen = (cur_coset_gen * cur_coset_gen) % field.modulus

        if r < num_rounds - 1:
            layer_seed = _derive_child_seed(seed_root, "fri_fold", r + 1)
            tree_r = _build_antipodal_tree(
                cur_evals, field=field, interpret=interpret, zk_seed=layer_seed
            )
            trees.append(tree_r)
            layer_roots.append(tree_r.root)
            transcript.absorb_ints(f"fri_layer_{r+1}_root", tree_r.root)

    final_constant = int(cur_evals[0]) % field.modulus
    if not bool(jnp.all(jnp.mod(cur_evals, field.modulus) == final_constant)):
        raise ValueError("FRI prover error: final folded coset is not constant.")
    transcript.absorb_ints("fri_final_constant", [final_constant])

    half_n0 = commitment.domain_size // 2
    query_indices = transcript.squeeze_query_indices(num_queries, half_n0, label="fri_query")

    query_traces: list[FRIQueryTrace] = []
    for q_idx in query_indices:
        rounds_trace: list[FRIQueryRound] = []
        idx = q_idx
        n_r = commitment.domain_size
        for r in range(num_rounds):
            half_r = n_r // 2
            pair_idx = idx % half_r
            opening = trees[r].open(pair_idx)
            rounds_trace.append(FRIQueryRound(pair_opening=opening))
            idx = pair_idx
            n_r = half_r
        query_traces.append(FRIQueryTrace(initial_pair_index=q_idx, rounds=rounds_trace))

    return FRIProof(
        layer_roots=layer_roots,
        final_constant=final_constant,
        query_traces=query_traces,
        degree_bound=commitment.degree_bound,
        blowup_factor=commitment.blowup_factor,
    )


def fri_verify(
    commitment: FRICommitment,
    proof: FRIProof,
    transcript: FiatShamirTranscript,
    num_queries: int = 6,
    field: PrimeField = BABYBEAR,
    interpret: bool | None = None,
) -> bool:
    """Verify a non-interactive FRI proximity proof."""
    num_rounds = commitment.degree_bound.bit_length() - 1
    if len(proof.layer_roots) != num_rounds:
        return False
    if proof.layer_roots[0] != commitment.lde_root:
        return False

    transcript.absorb_ints("fri_layer_0_root", commitment.lde_root)
    alphas: list[int] = []
    for r in range(num_rounds):
        alpha = transcript.squeeze_challenge(f"fri_alpha_{r}")
        alphas.append(alpha)
        if r < num_rounds - 1:
            transcript.absorb_ints(f"fri_layer_{r+1}_root", proof.layer_roots[r + 1])

    transcript.absorb_ints("fri_final_constant", [proof.final_constant])
    half_n0 = commitment.domain_size // 2
    expected_queries = transcript.squeeze_query_indices(
        num_queries, half_n0, label="fri_query"
    )
    if len(proof.query_traces) != len(expected_queries):
        return False

    inv_2 = pow(2, field.modulus - 2, field.modulus)

    for q_trace, expected_q in zip(proof.query_traces, expected_queries):
        if q_trace.initial_pair_index != expected_q:
            return False
        if len(q_trace.rounds) != num_rounds:
            return False

        idx = expected_q
        n_r = commitment.domain_size
        coset_gen = field.generator

        for r in range(num_rounds):
            half_r = n_r // 2
            pair_idx = idx % half_r
            round_open = q_trace.rounds[r].pair_opening
            if round_open.index != pair_idx or len(round_open.leaf_value) < 2:
                return False
            if not verify_merkle_opening(
                proof.layer_roots[r], round_open, field=field, interpret=interpret
            ):
                return False

            f_plus, f_minus = round_open.leaf_value[0], round_open.leaf_value[1]
            omega_r = field.root_of_unity(n_r)
            x_ri = (coset_gen * pow(omega_r, pair_idx, field.modulus)) % field.modulus

            f_even = ((f_plus + f_minus) * inv_2) % field.modulus
            two_x_inv = pow((2 * x_ri) % field.modulus, field.modulus - 2, field.modulus)
            f_odd = ((f_plus - f_minus) * two_x_inv) % field.modulus
            folded_val = (f_even + alphas[r] * f_odd) % field.modulus

            if r < num_rounds - 1:
                next_open = q_trace.rounds[r + 1].pair_opening
                if len(next_open.leaf_value) < 2:
                    return False
                next_half = half_r // 2
                expected_branch = 0 if pair_idx < next_half else 1
                if next_open.leaf_value[expected_branch] % field.modulus != folded_val:
                    return False
            else:
                if folded_val != (proof.final_constant % field.modulus):
                    return False

            idx = pair_idx
            n_r = half_r
            coset_gen = (coset_gen * coset_gen) % field.modulus

    return True


@dataclass(frozen=True)
class MultilinearCommitment:
    """Unified Monomial-Basis BaseFold commitment to a multilinear tensor over {0,1}^k."""

    hypercube_root: tuple[int, int, int, int]
    fri_commitment: FRICommitment
    num_vars: int
    original_shape: tuple[int, ...]
    num_mask_vars: int = 0

    @property
    def data_num_vars(self) -> int:
        return self.num_vars - self.num_mask_vars


@dataclass(frozen=True)
class MultilinearOpeningProof:
    """Interleaved Monomial-Basis BaseFold proof (1 pass unifying Sumcheck + FRI)."""

    point: list[int | FP4]
    evaluation: int | FP4
    sumcheck_round_evals: list[tuple[int | FP4, int | FP4, int | FP4]]
    fold_roots: list[tuple[int, int, int, int]]
    final_constant: int | FP4
    query_openings: list[list[MerkleOpening]]
    degree_bound: int
    blowup_factor: int
    challenge_field: str = "fp"
    pow_bits: int = 0
    pow_nonce: int = 0


@dataclass
class CommittedTensorState:
    """Prover-side state holding committed BaseFold LDE tree and hypercube table."""

    commitment: MultilinearCommitment
    hypercube_table: jax.Array
    monomial_coeffs: jax.Array
    fri_tree: MerkleTree
    fri_lde: jax.Array
    zk_seed: int | None = None

    @property
    def hypercube_tree(self) -> MerkleTree:
        return self.fri_tree


def _normalize_eval_point(
    point: Sequence[int | FP4], ext_field: QuarticExtensionField | None, field: PrimeField
) -> list[int | FP4]:
    p = field.modulus
    if ext_field is None:
        return [int(r) % p for r in point]
    out: list[FP4] = []
    for r in point:
        if isinstance(r, (tuple, list)):
            out.append((int(r[0]) % p, int(r[1]) % p, int(r[2]) % p, int(r[3]) % p))
        else:
            out.append((int(r) % p, 0, 0, 0))
    return out


def _as_fp4_elem(val: int | FP4, field: PrimeField) -> FP4:
    p = field.modulus
    if isinstance(val, (tuple, list)):
        return (int(val[0]) % p, int(val[1]) % p, int(val[2]) % p, int(val[3]) % p)
    return (int(val) % p, 0, 0, 0)


def _pad_point_for_blinding(
    point: Sequence[int | FP4],
    num_mask_vars: int,
    ext_field: QuarticExtensionField | None,
) -> list[int | FP4]:
    if num_mask_vars <= 0:
        return list(point)
    zero = ext_field.scalar_zero() if ext_field is not None else 0
    return [zero] * num_mask_vars + list(point)


def _even_odd_barycentric_fold_fp(
    vec: jax.Array, alpha: int, field: PrimeField
) -> jax.Array:
    """Fold `(N,)` vector by even/odd pairs: `(1 - alpha) * vec[0::2] + alpha * vec[1::2]`."""
    even = vec[0::2]
    odd = vec[1::2]
    diff = field.sub(odd, even)
    return field.add(even, field.mul(diff, alpha % field.modulus))


def _even_odd_barycentric_fold_fp4(
    vec: jax.Array, alpha: FP4, ext_field: QuarticExtensionField
) -> jax.Array:
    """Fold `(N,)` or `(N, 4)` vector by even/odd pairs in F_{p^4}."""
    base = ext_field.base
    alpha_arr = jnp.asarray([int(c) % base.modulus for c in alpha], dtype=jnp.int64)
    even = vec[0::2]
    odd = vec[1::2]
    if vec.ndim == 1:
        diff_b = base.sub(odd, even)
        return ext_field.add(
            ext_field.embed_base(even), ext_field.mul_base(alpha_arr[None, :], diff_b)
        )
    diff = ext_field.sub(odd, even)
    return ext_field.add(even, ext_field.mul(diff, alpha_arr[None, :]))


def _even_odd_sumcheck_evals_fp(
    c_vec: jax.Array, m_vec: jax.Array, field: PrimeField
) -> tuple[int, int, int]:
    """Compute `[S(0), S(1), S(2)]` for even/odd paired Sumcheck over F_p."""
    # Pallas sumcheck kernel expects [first_half, second_half]; arrange even||odd
    c0, c1 = c_vec[0::2], c_vec[1::2]
    m0, m1 = m_vec[0::2], m_vec[1::2]
    if c0.shape[0] == 1:
        p = field.modulus
        cv0, cv1 = int(c0[0]) % p, int(c1[0]) % p
        mv0, mv1 = int(m0[0]) % p, int(m1[0]) % p
        s0 = (cv0 * mv0) % p
        s1 = (cv1 * mv1) % p
        s2 = (((2 * cv1 - cv0) % p) * ((2 * mv1 - mv0) % p)) % p
        return (s0, s1, s2)
    evals = pallas_sumcheck_deg2_round(
        jnp.concatenate([c0, c1], axis=0),
        jnp.concatenate([m0, m1], axis=0),
        field=field,
    )
    return (
        int(evals[0]) % field.modulus,
        int(evals[1]) % field.modulus,
        int(evals[2]) % field.modulus,
    )


def _even_odd_sumcheck_evals_fp4(
    c_vec: jax.Array, m_vec: jax.Array, ext_field: QuarticExtensionField
) -> tuple[FP4, FP4, FP4]:
    """Compute `[S(0), S(1), S(2)]` in F_{p^4} for even/odd paired Sumcheck."""
    p = ext_field.base.modulus
    c4 = ext_field.embed_base(c_vec) if c_vec.ndim == 1 else c_vec
    m4 = ext_field.embed_base(m_vec) if m_vec.ndim == 1 else m_vec
    c0, c1 = c4[0::2], c4[1::2]
    m0, m1 = m4[0::2], m4[1::2]
    if c0.shape[0] == 1:
        cv0 = tuple(int(x) % p for x in c0[0])
        cv1 = tuple(int(x) % p for x in c1[0])
        mv0 = tuple(int(x) % p for x in m0[0])
        mv1 = tuple(int(x) % p for x in m1[0])
        s0 = ext_field.scalar_mul(cv0, mv0)  # type: ignore[arg-type]
        s1 = ext_field.scalar_mul(cv1, mv1)  # type: ignore[arg-type]
        c2 = ext_field.scalar_sub(ext_field.scalar_add(cv1, cv1), cv0)  # type: ignore[arg-type]
        m2 = ext_field.scalar_sub(ext_field.scalar_add(mv1, mv1), mv0)  # type: ignore[arg-type]
        s2 = ext_field.scalar_mul(c2, m2)
        return (s0, s1, s2)
    evals = pallas_sumcheck_deg2_round_fp4(
        jnp.concatenate([c0, c1], axis=0),
        jnp.concatenate([m0, m1], axis=0),
        ext_field=ext_field,
    )
    return tuple(  # type: ignore[return-value]
        (
            int(evals[i, 0]) % p,
            int(evals[i, 1]) % p,
            int(evals[i, 2]) % p,
            int(evals[i, 3]) % p,
        )
        for i in range(3)
    )


def _compute_final_monomial_scalar(
    padded_point: Sequence[int | FP4],
    alphas: Sequence[int | FP4],
    ext_field: QuarticExtensionField | None,
    field: PrimeField,
) -> int | FP4:
    """Closed-form O(k) scalar value `M_final = prod_j ((1 - alpha_{k-1-j}) + alpha_{k-1-j} * z_j)`."""
    k = len(padded_point)
    p = field.modulus
    if ext_field is None:
        acc = 1
        for j in range(k):
            zj = int(padded_point[j]) % p
            a = int(alphas[k - 1 - j]) % p
            term = ((1 - a) + a * zj) % p
            acc = (acc * term) % p
        return acc
    acc4: FP4 = (1, 0, 0, 0)
    one4: FP4 = (1, 0, 0, 0)
    for j in range(k):
        zj = _as_fp4_elem(padded_point[j], field)
        a = _as_fp4_elem(alphas[k - 1 - j], field)
        one_minus_a = ext_field.scalar_sub(one4, a)
        term = ext_field.scalar_add(one_minus_a, ext_field.scalar_mul(a, zj))
        acc4 = ext_field.scalar_mul(acc4, term)
    return acc4


def _verify_basefold_folding_layers(
    padded_point: Sequence[int | FP4],
    evaluation: int | FP4,
    sumcheck_round_evals: Sequence[tuple[int | FP4, int | FP4, int | FP4]],
    fold_roots: Sequence[tuple[int, int, int, int]],
    final_constant: int | FP4,
    alphas: Sequence[int | FP4],
    num_vars: int,
    domain_size: int,
    ext_field: QuarticExtensionField | None,
    field: PrimeField,
) -> tuple[bool, int | FP4]:
    """Verify Interleaved BaseFold Sumcheck claim down to `final_constant * M_final`."""
    if len(sumcheck_round_evals) != num_vars or len(fold_roots) != num_vars:
        return False, 0

    p = field.modulus
    if ext_field is None:
        expected_sum = int(evaluation) % p
        for s in range(num_vars):
            s0, s1, s2 = (
                int(sumcheck_round_evals[s][0]) % p,
                int(sumcheck_round_evals[s][1]) % p,
                int(sumcheck_round_evals[s][2]) % p,
            )
            if (s0 + s1) % p != expected_sum:
                return False, 0
            expected_sum = field.interpolate_and_eval_small(
                [0, 1, 2], [s0, s1, s2], int(alphas[s]) % p
            )
        m_final = int(_compute_final_monomial_scalar(padded_point, alphas, None, field))
        if (int(final_constant) * m_final) % p != expected_sum:
            return False, 0
        return True, expected_sum

    expected4 = _as_fp4_elem(evaluation, field)
    for s in range(num_vars):
        s0 = _as_fp4_elem(sumcheck_round_evals[s][0], field)
        s1 = _as_fp4_elem(sumcheck_round_evals[s][1], field)
        s2 = _as_fp4_elem(sumcheck_round_evals[s][2], field)
        if ext_field.scalar_add(s0, s1) != expected4:
            return False, (0, 0, 0, 0)
        expected4 = ext_field.scalar_interpolate_and_eval(
            [0, 1, 2], [s0, s1, s2], _as_fp4_elem(alphas[s], field)
        )
    m_final4 = _compute_final_monomial_scalar(padded_point, alphas, ext_field, field)
    fc4 = _as_fp4_elem(final_constant, field)
    if ext_field.scalar_mul(fc4, m_final4) != expected4:  # type: ignore[arg-type]
        return False, (0, 0, 0, 0)
    return True, expected4


def _validate_blowup_factor(blowup_factor: int) -> None:
    if blowup_factor < 2 or (blowup_factor & (blowup_factor - 1)) != 0:
        raise ValueError(f"blowup_factor must be a power of 2 >= 2, got {blowup_factor}")


def commit_multilinear(
    tensor: jax.Array,
    blowup_factor: int = 4,
    field: PrimeField = BABYBEAR,
    interpret: bool | None = None,
    zk_seed: int | None = None,
    zk_blinding: bool = False,
    num_queries: int = 4,
) -> CommittedTensorState:
    """Commit to a tensor via Unified Monomial-Basis BaseFold (with optional 2Q-query ZK blinding)."""
    _validate_blowup_factor(blowup_factor)
    orig_shape = tuple(tensor.shape)
    table, data_vars = pad_to_hypercube(tensor, field=field)
    num_mask_vars = 0
    if zk_blinding:
        if zk_seed is None:
            raise ValueError("`zk_blinding=True` requires a non-None `zk_seed`.")
        table, num_mask_vars = _apply_zk_blinding(
            table, data_vars, zk_seed, num_queries, field, seed_tag="commit_blind"
        )
    total_vars = data_vars + num_mask_vars
    monomial_coeffs = pallas_mobius_transform(table, field=field, interpret=interpret)

    fri_comm, fri_tree, fri_lde = fri_commit(
        monomial_coeffs,
        blowup_factor=blowup_factor,
        from_evals=False,
        field=field,
        interpret=interpret,
        zk_seed=zk_seed,
    )
    comm = MultilinearCommitment(
        hypercube_root=fri_comm.lde_root,
        fri_commitment=fri_comm,
        num_vars=total_vars,
        original_shape=orig_shape,
        num_mask_vars=num_mask_vars,
    )
    return CommittedTensorState(
        commitment=comm,
        hypercube_table=table,
        monomial_coeffs=monomial_coeffs,
        fri_tree=fri_tree,
        fri_lde=fri_lde,
        zk_seed=zk_seed,
    )


def open_multilinear(
    state: CommittedTensorState,
    point: Sequence[int | FP4],
    transcript: FiatShamirTranscript,
    num_queries: int = 6,
    field: PrimeField = BABYBEAR,
    ext_field: QuarticExtensionField | None = None,
    interpret: bool | None = None,
    pow_bits: int = 0,
) -> MultilinearOpeningProof:
    """Prove `~W(point) = v` via 1-pass Interleaved Monomial BaseFold over F_p or F_{p^4}."""
    k_total = state.commitment.num_vars
    k_data = state.commitment.data_num_vars
    if len(point) != k_data:
        raise ValueError(f"Expected point of length {k_data}, got {len(point)}")

    p = field.modulus
    norm_point = _normalize_eval_point(point, ext_field, field)
    padded_point = _pad_point_for_blinding(
        norm_point, state.commitment.num_mask_vars, ext_field
    )

    lde_root = state.commitment.fri_commitment.lde_root
    transcript.absorb_ints("bf_open_root", lde_root)
    if ext_field is None:
        transcript.absorb_ints("bf_open_point", norm_point)  # type: ignore[arg-type]
    else:
        transcript.absorb_fp4("bf_open_point", norm_point)  # type: ignore[arg-type]

    c_cur: jax.Array = state.monomial_coeffs
    if ext_field is None:
        m_cur: jax.Array = build_monomial_table(padded_point, field=field)  # type: ignore[arg-type]
    else:
        m_cur = build_monomial_table_fp4(padded_point, ext_field=ext_field)  # type: ignore[arg-type]

    f_cur: jax.Array = state.fri_lde
    cur_coset_gen = field.generator
    trees: list[MerkleTree] = [state.fri_tree]
    fold_roots: list[tuple[int, int, int, int]] = [lde_root]
    round_evals: list[tuple[int | FP4, int | FP4, int | FP4]] = []

    if ext_field is None:
        eval_scalar: int | FP4 = int(
            jnp.mod(jnp.sum(field.mul(c_cur, m_cur)), p)
        )
        transcript.absorb_ints("bf_evaluation", [eval_scalar])
    else:
        eval_vec = jnp.mod(
            jnp.sum(ext_field.mul_base(m_cur, c_cur), axis=0), p
        )
        eval_scalar = (
            int(eval_vec[0]) % p,
            int(eval_vec[1]) % p,
            int(eval_vec[2]) % p,
            int(eval_vec[3]) % p,
        )
        transcript.absorb_fp4("bf_evaluation", [eval_scalar])

    for s in range(k_total):
        if ext_field is None:
            sc_s = _even_odd_sumcheck_evals_fp(c_cur, m_cur, field)
            round_evals.append(sc_s)
            transcript.absorb_ints(f"bf_sc_{s}", list(sc_s))
            alpha_s = transcript.squeeze_challenge(f"bf_alpha_{s}")
            c_cur = _even_odd_barycentric_fold_fp(c_cur, alpha_s, field)
            m_cur = _even_odd_barycentric_fold_fp(m_cur, alpha_s, field)
            f_cur = _barycentric_fold_codeword_fp(f_cur, alpha_s, cur_coset_gen, field)
        else:
            sc4_s = _even_odd_sumcheck_evals_fp4(c_cur, m_cur, ext_field)
            round_evals.append(sc4_s)
            transcript.absorb_fp4(f"bf_sc_{s}", list(sc4_s))
            alpha4_s = transcript.squeeze_challenge_fp4(f"bf_alpha_{s}")
            c_cur = _even_odd_barycentric_fold_fp4(c_cur, alpha4_s, ext_field)
            m_cur = _even_odd_barycentric_fold_fp4(m_cur, alpha4_s, ext_field)
            f_cur = _barycentric_fold_codeword_fp4(
                f_cur, alpha4_s, cur_coset_gen, ext_field
            )

        cur_coset_gen = (cur_coset_gen * cur_coset_gen) % p
        if s < k_total - 1:
            layer_seed = _derive_child_seed(state.zk_seed, "basefold_layer", s + 1)
            t_s = _build_antipodal_tree(
                f_cur, field=field, interpret=interpret, zk_seed=layer_seed
            )
            trees.append(t_s)
            fold_roots.append(t_s.root)
            transcript.absorb_ints(f"bf_fold_root_{s + 1}", t_s.root)

    if ext_field is None:
        final_const: int | FP4 = int(f_cur[0]) % p
        if not bool(jnp.all(jnp.mod(f_cur, p) == final_const)):
            raise ValueError("BaseFold prover error: final folded coset not constant.")
        transcript.absorb_ints("bf_final_const", [final_const])
    else:
        final_const = (
            int(f_cur[0, 0]) % p,
            int(f_cur[0, 1]) % p,
            int(f_cur[0, 2]) % p,
            int(f_cur[0, 3]) % p,
        )
        fc_arr = jnp.asarray(final_const, dtype=jnp.int64)[None, :]
        if not bool(jnp.all(jnp.mod(f_cur, p) == fc_arr)):
            raise ValueError("BaseFold F_{p^4} prover error: final coset not constant.")
        transcript.absorb_fp4("bf_final_const", [final_const])

    half_n0 = state.commitment.fri_commitment.domain_size // 2
    pow_nonce = transcript.grind_pow(pow_bits, label="pcs_query")
    query_indices = transcript.squeeze_query_indices(
        num_queries, half_n0, label="bf_query"
    )
    query_openings: list[list[MerkleOpening]] = []
    for q_idx in query_indices:
        trace: list[MerkleOpening] = []
        idx = q_idx
        n_s = state.commitment.fri_commitment.domain_size
        for s in range(k_total):
            half_s = n_s // 2
            pair_idx = idx % half_s
            trace.append(trees[s].open(pair_idx))
            idx = pair_idx
            n_s = half_s
        query_openings.append(trace)

    return MultilinearOpeningProof(
        point=norm_point,
        evaluation=eval_scalar,
        sumcheck_round_evals=round_evals,
        fold_roots=fold_roots,
        final_constant=final_const,
        query_openings=query_openings,
        degree_bound=state.commitment.fri_commitment.degree_bound,
        blowup_factor=state.commitment.fri_commitment.blowup_factor,
        challenge_field="fp" if ext_field is None else "fp4",
        pow_bits=pow_bits,
        pow_nonce=pow_nonce,
    )


def _verify_fold_step(
    open_s: MerkleOpening,
    next_leaf: Sequence[int] | None,
    root_s: tuple[int, int, int, int],
    pair_idx: int,
    next_pair_half: int,
    n_s: int,
    coset_gen: int,
    alpha: int | FP4,
    final_constant: int | FP4,
    is_layer0_base: bool,
    ext_field: QuarticExtensionField | None,
    field: PrimeField,
    interpret: bool | None,
) -> bool:
    """Verify one Merkle opening + antipodal barycentric folding relation."""
    p = field.modulus
    inv_2 = pow(2, p - 2, p)
    min_len = 8 if (ext_field is not None and not is_layer0_base) else 2
    if open_s.index != pair_idx or len(open_s.leaf_value) < min_len:
        return False
    if not verify_merkle_opening(root_s, open_s, field=field, interpret=interpret):
        return False

    omega_s = field.root_of_unity(n_s)
    x_si = (coset_gen * pow(omega_s, pair_idx, p)) % p
    two_x_inv = pow((2 * x_si) % p, p - 2, p)

    if ext_field is None:
        fp_plus, fp_minus = open_s.leaf_value[0], open_s.leaf_value[1]
        f_even = ((fp_plus + fp_minus) * inv_2) % p
        f_odd = ((fp_plus - fp_minus) * two_x_inv) % p
        alpha_i = int(alpha) % p
        folded_fp = (f_even + alpha_i * (f_odd - f_even)) % p
        if next_leaf is not None:
            br = 0 if pair_idx < next_pair_half else 1
            return len(next_leaf) >= 2 and next_leaf[br] % p == folded_fp
        return folded_fp == (int(final_constant) % p)

    if is_layer0_base:
        f_p4: FP4 = (open_s.leaf_value[0] % p, 0, 0, 0)
        f_m4: FP4 = (open_s.leaf_value[1] % p, 0, 0, 0)
    else:
        lv = open_s.leaf_value
        f_p4 = (lv[0] % p, lv[1] % p, lv[2] % p, lv[3] % p)
        f_m4 = (lv[4] % p, lv[5] % p, lv[6] % p, lv[7] % p)
    f_even4 = ext_field.scalar_mul_base(ext_field.scalar_add(f_p4, f_m4), inv_2)
    f_odd4 = ext_field.scalar_mul_base(ext_field.scalar_sub(f_p4, f_m4), two_x_inv)
    alpha4 = _as_fp4_elem(alpha, field)
    folded4 = ext_field.scalar_add(
        f_even4, ext_field.scalar_mul(ext_field.scalar_sub(f_odd4, f_even4), alpha4)
    )
    if next_leaf is not None:
        if len(next_leaf) < 8:
            return False
        br = 0 if pair_idx < next_pair_half else 4
        next_val4 = (
            next_leaf[br] % p,
            next_leaf[br + 1] % p,
            next_leaf[br + 2] % p,
            next_leaf[br + 3] % p,
        )
        return next_val4 == folded4
    return folded4 == _as_fp4_elem(final_constant, field)


def _verify_query_traces_interleaved(
    query_openings: Sequence[Sequence[MerkleOpening]],
    query_indices: Sequence[int],
    fold_roots: Sequence[tuple[int, int, int, int]],
    alphas: Sequence[int | FP4],
    final_constant: int | FP4,
    num_vars: int,
    domain_size: int,
    ext_field: QuarticExtensionField | None,
    field: PrimeField,
    interpret: bool | None,
) -> bool:
    """Verify Merkle paths and barycentric antipodal folding across layers `0..k-1`."""
    p = field.modulus
    for trace, q_idx in zip(query_openings, query_indices):
        if len(trace) != num_vars:
            return False
        idx = q_idx
        n_s = domain_size
        coset_gen = field.generator

        for s in range(num_vars):
            half_s = n_s // 2
            pair_idx = idx % half_s
            next_leaf = trace[s + 1].leaf_value if s < num_vars - 1 else None
            if not _verify_fold_step(
                open_s=trace[s],
                next_leaf=next_leaf,
                root_s=fold_roots[s],
                pair_idx=pair_idx,
                next_pair_half=half_s // 2,
                n_s=n_s,
                coset_gen=coset_gen,
                alpha=alphas[s],
                final_constant=final_constant,
                is_layer0_base=(s == 0),
                ext_field=ext_field,
                field=field,
                interpret=interpret,
            ):
                return False
            idx = pair_idx
            n_s = half_s
            coset_gen = (coset_gen * coset_gen) % p
    return True


def verify_multilinear_opening(
    commitment: MultilinearCommitment,
    proof: MultilinearOpeningProof,
    transcript: FiatShamirTranscript,
    num_queries: int = 6,
    field: PrimeField = BABYBEAR,
    ext_field: QuarticExtensionField | None = None,
    interpret: bool | None = None,
    pow_bits: int | None = None,
) -> bool:
    """Verify a 1-pass Interleaved BaseFold `MultilinearOpeningProof`."""
    expected_mode = "fp" if ext_field is None else "fp4"
    if proof.challenge_field != expected_mode:
        return False
    if pow_bits is not None and proof.pow_bits != pow_bits:
        return False
    eff_pow = proof.pow_bits if pow_bits is None else pow_bits

    k_total = commitment.num_vars
    k_data = commitment.data_num_vars
    if len(proof.point) != k_data or len(proof.fold_roots) != k_total:
        return False
    lde_root = commitment.fri_commitment.lde_root
    if commitment.hypercube_root != lde_root or proof.fold_roots[0] != lde_root:
        return False
    if commitment.fri_commitment.degree_bound != (1 << k_total):
        return False
    if commitment.fri_commitment.domain_size != (
        commitment.fri_commitment.degree_bound * commitment.fri_commitment.blowup_factor
    ):
        return False

    norm_point = _normalize_eval_point(proof.point, ext_field, field)
    padded_point = _pad_point_for_blinding(
        norm_point, commitment.num_mask_vars, ext_field
    )

    transcript.absorb_ints("bf_open_root", lde_root)
    if ext_field is None:
        transcript.absorb_ints("bf_open_point", norm_point)  # type: ignore[arg-type]
        transcript.absorb_ints("bf_evaluation", [int(proof.evaluation) % field.modulus])  # type: ignore[arg-type]
    else:
        transcript.absorb_fp4("bf_open_point", norm_point)  # type: ignore[arg-type]
        transcript.absorb_fp4("bf_evaluation", [_as_fp4_elem(proof.evaluation, field)])

    if len(proof.sumcheck_round_evals) != k_total:
        return False

    alphas: list[int | FP4] = []
    for s in range(k_total):
        if ext_field is None:
            sc_s = [int(x) % field.modulus for x in proof.sumcheck_round_evals[s]]  # type: ignore[arg-type]
            transcript.absorb_ints(f"bf_sc_{s}", sc_s)
            alphas.append(transcript.squeeze_challenge(f"bf_alpha_{s}"))
        else:
            sc4_s = [_as_fp4_elem(x, field) for x in proof.sumcheck_round_evals[s]]
            transcript.absorb_fp4(f"bf_sc_{s}", sc4_s)
            alphas.append(transcript.squeeze_challenge_fp4(f"bf_alpha_{s}"))
        if s < k_total - 1:
            transcript.absorb_ints(f"bf_fold_root_{s + 1}", proof.fold_roots[s + 1])

    if ext_field is None:
        transcript.absorb_ints("bf_final_const", [int(proof.final_constant) % field.modulus])  # type: ignore[arg-type]
    else:
        transcript.absorb_fp4("bf_final_const", [_as_fp4_elem(proof.final_constant, field)])

    ok_sc, _ = _verify_basefold_folding_layers(
        padded_point=padded_point,
        evaluation=proof.evaluation,
        sumcheck_round_evals=proof.sumcheck_round_evals,
        fold_roots=proof.fold_roots,
        final_constant=proof.final_constant,
        alphas=alphas,
        num_vars=k_total,
        domain_size=commitment.fri_commitment.domain_size,
        ext_field=ext_field,
        field=field,
    )
    if not ok_sc:
        return False

    half_n0 = commitment.fri_commitment.domain_size // 2
    if not transcript.verify_pow(proof.pow_nonce, eff_pow, label="pcs_query"):
        return False
    expected_queries = transcript.squeeze_query_indices(
        num_queries, half_n0, label="bf_query"
    )
    if len(proof.query_openings) != len(expected_queries):
        return False

    return _verify_query_traces_interleaved(
        query_openings=proof.query_openings,
        query_indices=expected_queries,
        fold_roots=proof.fold_roots,
        alphas=alphas,
        final_constant=proof.final_constant,
        num_vars=k_total,
        domain_size=commitment.fri_commitment.domain_size,
        ext_field=ext_field,
        field=field,
        interpret=interpret,
    )


# ==============================================================================
# Column-Packed Merkle Trees & Batched Multi-Opening BaseFold PCS
# ==============================================================================


@dataclass(frozen=True)
class PackedMultilinearCommitment:
    """Single Poseidon2 Merkle commitment over `num_polys` equal-size Reed-Solomon LDEs."""

    lde_root: tuple[int, int, int, int]
    num_polys: int
    num_vars: int
    blowup_factor: int
    domain_size: int
    num_mask_vars: int = 0

    @property
    def data_num_vars(self) -> int:
        return self.num_vars - self.num_mask_vars


@dataclass
class PackedCommittedState:
    """Prover state for a column-packed Merkle commitment."""

    commitment: PackedMultilinearCommitment
    hypercube_tables: list[jax.Array]
    monomial_coeffs: list[jax.Array]
    lde_evals: list[jax.Array]
    tree: MerkleTree
    zk_seed: int | None = None


@dataclass(frozen=True)
class BatchedMultilinearOpeningProof:
    """Single batched proof opening `U` polynomials across `M` claims into ONE BaseFold."""

    num_vars: int
    blowup_factor: int
    domain_size: int
    challenge_field: str
    claim_evals_at_z: list[int | FP4]
    batch_sumcheck_round_evals: list[tuple[int | FP4, int | FP4, int | FP4]]
    z_star: list[int | FP4]
    combined_eval_at_z: int | FP4
    basefold_sumcheck_round_evals: list[tuple[int | FP4, int | FP4, int | FP4]]
    fold_roots: list[tuple[int, int, int, int]]
    final_constant: int | FP4
    layer0_tree_openings: list[list[MerkleOpening]]  # [query_idx][unique_tree_idx]
    folded_layer_openings: list[list[MerkleOpening]]  # [query_idx][layer s-1]
    pow_bits: int = 0
    pow_nonce: int = 0


def commit_multilinear_packed(
    tables: Sequence[jax.Array],
    blowup_factor: int = 4,
    field: PrimeField = BABYBEAR,
    interpret: bool | None = None,
    zk_seed: int | None = None,
    zk_blinding: bool = False,
    num_queries: int = 4,
    target_num_vars: int | None = None,
) -> PackedCommittedState:
    """Commit multiple base-field tables in ONE column-packed Poseidon2 Merkle tree.

    When `target_num_vars` is provided, every table with `k_d <= target_num_vars` is
    extended to `2^target_num_vars` (with random Vandermonde masks if `zk_blinding=True`
    or zero-prefix padding otherwise), allowing tensors of nearby sizes to share one tree.
    """
    if not tables:
        raise ValueError("`tables` must be non-empty.")
    _validate_blowup_factor(blowup_factor)

    raw_tables: list[tuple[jax.Array, int]] = []
    max_data_vars = 0
    for t in tables:
        flat, k_d = pad_to_hypercube(t, field=field)
        max_data_vars = max(max_data_vars, k_d)
        raw_tables.append((flat, k_d))

    if target_num_vars is None:
        if zk_blinding:
            total_vars = max(
                k_d + compute_zk_mask_vars(k_d, num_queries) for _, k_d in raw_tables
            )
        else:
            total_vars = max_data_vars
    else:
        if target_num_vars < max_data_vars:
            raise ValueError(
                f"target_num_vars={target_num_vars} < max table num_vars={max_data_vars}"
            )
        total_vars = target_num_vars

    n_total = 1 << total_vars
    proc_tables: list[jax.Array] = []
    for idx, (flat, k_d) in enumerate(raw_tables):
        n_data = 1 << k_d
        if n_total > n_data:
            pad_len = n_total - n_data
            if zk_blinding:
                if zk_seed is None:
                    raise ValueError("`zk_blinding=True` requires a non-None `zk_seed`.")
                m_seed = _derive_child_seed(zk_seed, f"packed_{idx}", k_d)
                rng = np.random.default_rng(int(m_seed) & ((1 << 63) - 1))
                masks = rng.integers(0, field.modulus, size=(pad_len,), dtype=np.int64)
                p_tbl = jnp.concatenate([flat, jnp.asarray(masks, dtype=np.int64)], axis=0)
            else:
                p_tbl = jnp.pad(flat, (0, pad_len))
            proc_tables.append(p_tbl)
        else:
            proc_tables.append(flat)

    num_mask_vars = total_vars - max_data_vars
    deg_bound = 1 << total_vars
    domain_size = deg_bound * blowup_factor
    half_d = domain_size // 2

    monomials: list[jax.Array] = []
    ldes: list[jax.Array] = []
    leaf_cols: list[jax.Array] = []
    for p_tbl in proc_tables:
        coeffs = pallas_mobius_transform(p_tbl, field=field, interpret=interpret)
        lde, _ = pallas_coset_lde(
            coeffs,
            blowup_factor=blowup_factor,
            from_evals=False,
            field=field,
            interpret=interpret,
        )
        monomials.append(coeffs)
        ldes.append(lde)
        leaf_cols.append(lde[:half_d])
        leaf_cols.append(lde[half_d:])

    packed_leaves = jnp.stack(leaf_cols, axis=1)  # (half_d, 2 * B)
    tree = MerkleTree(packed_leaves, field=field, interpret=interpret, zk_seed=zk_seed)
    comm = PackedMultilinearCommitment(
        lde_root=tree.root,
        num_polys=len(proc_tables),
        num_vars=total_vars,
        blowup_factor=blowup_factor,
        domain_size=domain_size,
        num_mask_vars=num_mask_vars,
    )
    return PackedCommittedState(
        commitment=comm,
        hypercube_tables=proc_tables,
        monomial_coeffs=monomials,
        lde_evals=ldes,
        tree=tree,
        zk_seed=zk_seed,
    )


def _eval_eq_scalar(r: Sequence[int], z: Sequence[int], field: PrimeField) -> int:
    p = field.modulus
    acc = 1
    for ri, zi in zip(r, z):
        term = (ri * zi + ((1 - ri) % p) * ((1 - zi) % p)) % p
        acc = (acc * term) % p
    return acc


def _eval_eq_scalar_fp4(
    r: Sequence[FP4], z: Sequence[FP4], ext_field: QuarticExtensionField
) -> FP4:
    one4: FP4 = (1, 0, 0, 0)
    acc: FP4 = (1, 0, 0, 0)
    for ri, zi in zip(r, z):
        one_minus_r = ext_field.scalar_sub(one4, ri)
        one_minus_z = ext_field.scalar_sub(one4, zi)
        term = ext_field.scalar_add(
            ext_field.scalar_mul(ri, zi),
            ext_field.scalar_mul(one_minus_r, one_minus_z),
        )
        acc = ext_field.scalar_mul(acc, term)
    return acc


def open_multilinear_batch(
    poly_entries: Sequence[
        tuple[CommittedTensorState | PackedCommittedState, int, int]
    ],
    claims: Sequence[tuple[int, Sequence[int | FP4], int | FP4]],
    transcript: FiatShamirTranscript,
    num_queries: int = 4,
    field: PrimeField = BABYBEAR,
    ext_field: QuarticExtensionField | None = None,
    interpret: bool | None = None,
    zk_seed: int | None = None,
    pow_bits: int = 0,
) -> BatchedMultilinearOpeningProof:
    """Open `U` committed polynomials across `M` claims using ONE Batched Interleaved BaseFold.

    Args:
        poly_entries: `U` items `(state, poly_col_idx, num_mask_vars)` all sharing `state.commitment.num_vars == k_total`.
        claims: `M` items `(poly_idx, logical_point, claimed_eval)` where `len(logical_point) == k_total - num_mask_vars`.
    """
    if not poly_entries or not claims:
        raise ValueError("Batch opening requires non-empty `poly_entries` and `claims`.")

    p = field.modulus
    u_count = len(poly_entries)
    k_total = poly_entries[0][0].commitment.num_vars
    blowup = (
        poly_entries[0][0].commitment.fri_commitment.blowup_factor
        if isinstance(poly_entries[0][0], CommittedTensorState)
        else poly_entries[0][0].commitment.blowup_factor
    )
    domain_size = (1 << k_total) * blowup

    # Deduplicate Layer-0 Merkle trees preserving deterministic order
    unique_trees: list[MerkleTree] = []
    tree_id_map: dict[int, int] = {}
    poly_tree_map: list[tuple[int, int]] = []  # (unique_tree_idx, col_idx)
    tables_list: list[jax.Array] = []
    coeffs_list: list[jax.Array] = []
    ldes_list: list[jax.Array] = []

    for st, col_idx, mask_vars in poly_entries:
        if st.commitment.num_vars != k_total:
            raise ValueError("All batched polynomials must share committed `num_vars`.")
        st_blowup = (
            st.commitment.fri_commitment.blowup_factor
            if isinstance(st, CommittedTensorState)
            else st.commitment.blowup_factor
        )
        if st_blowup != blowup:
            raise ValueError(
                f"All batched polynomials must share blowup_factor={blowup}, got {st_blowup}."
            )
        if isinstance(st, CommittedTensorState):
            tree = st.fri_tree
            tbl = st.hypercube_table
            mon = st.monomial_coeffs
            lde = st.fri_lde
        else:
            tree = st.tree
            tbl = st.hypercube_tables[col_idx]
            mon = st.monomial_coeffs[col_idx]
            lde = st.lde_evals[col_idx]
        obj_key = id(tree)
        if obj_key not in tree_id_map:
            tree_id_map[obj_key] = len(unique_trees)
            unique_trees.append(tree)
        poly_tree_map.append((tree_id_map[obj_key], col_idx))
        tables_list.append(tbl)
        coeffs_list.append(mon)
        ldes_list.append(lde)

    # Absorb batch layout & all claims into transcript
    transcript.absorb_ints("batch_meta", [k_total, u_count, len(claims)])
    for tr_idx, col_idx in poly_tree_map:
        transcript.absorb_ints("batch_tree_root", unique_trees[tr_idx].root)
        transcript.absorb_ints("batch_col", [tr_idx, col_idx])

    norm_claims: list[tuple[int, list[int | FP4], int | FP4]] = []
    for u_idx, pt, val in claims:
        mask_vars = poly_entries[u_idx][2]
        npt = _normalize_eval_point(pt, ext_field, field)
        ppt = _pad_point_for_blinding(npt, mask_vars, ext_field)
        if len(ppt) != k_total:
            raise ValueError(
                f"Point length mismatch for poly {u_idx}: got {len(ppt)}, expected {k_total}"
            )
        transcript.absorb_ints("batch_claim_u", [u_idx])
        if ext_field is None:
            v_norm: int | FP4 = int(val) % p
            transcript.absorb_ints("batch_claim_pt", ppt)  # type: ignore[arg-type]
            transcript.absorb_ints("batch_claim_val", [v_norm])  # type: ignore[arg-type]
        else:
            v_norm = _as_fp4_elem(val, field)
            transcript.absorb_fp4("batch_claim_pt", ppt)  # type: ignore[arg-type]
            transcript.absorb_fp4("batch_claim_val", [v_norm])
        norm_claims.append((u_idx, ppt, v_norm))

    # Step A: Single-Point Reduction Sumcheck over E
    if ext_field is None:
        lam = transcript.squeeze_challenge("batch_lambda")
        e_mat = jnp.zeros((u_count, 1 << k_total), dtype=jnp.int64)
        cur_pow = 1
        for u_idx, ppt, _ in norm_claims:
            eq_t = build_eq_table(ppt, field=field)  # type: ignore[arg-type]
            updated = field.add(e_mat[u_idx], field.mul(eq_t, cur_pow))
            e_mat = e_mat.at[u_idx].set(updated)
            cur_pow = (cur_pow * lam) % p
        p_mat = jnp.stack(tables_list, axis=0)
    else:
        lam4 = transcript.squeeze_challenge_fp4("batch_lambda")
        e_mat = jnp.zeros((u_count, 1 << k_total, 4), dtype=jnp.int64)
        cur_pow4: FP4 = (1, 0, 0, 0)
        for u_idx, ppt, _ in norm_claims:
            eq_t4 = build_eq_table_fp4(ppt, ext_field=ext_field)  # type: ignore[arg-type]
            pow_arr = jnp.asarray(cur_pow4, dtype=jnp.int64)[None, :]
            term4 = ext_field.mul(eq_t4, pow_arr)
            e_mat = e_mat.at[u_idx].set(ext_field.add(e_mat[u_idx], term4))
            cur_pow4 = ext_field.scalar_mul(cur_pow4, lam4)
        p_mat = ext_field.embed_base(jnp.stack(tables_list, axis=0))

    batch_rounds: list[tuple[int | FP4, int | FP4, int | FP4]] = []
    z_star: list[int | FP4] = []

    e_cur = e_mat
    p_cur = p_mat
    for s in range(k_total):
        if ext_field is None:
            sc_raw = batch_sumcheck_deg2_round_fp(e_cur, p_cur, field=field, interpret=interpret)
            sc_s: tuple[int | FP4, int | FP4, int | FP4] = (
                int(sc_raw[0]) % p,
                int(sc_raw[1]) % p,
                int(sc_raw[2]) % p,
            )
            batch_rounds.append(sc_s)
            transcript.absorb_ints(f"batch_sc_{s}", list(sc_s))  # type: ignore[arg-type]
            z_s = transcript.squeeze_challenge(f"batch_z_{s}")
            z_star.append(z_s)
            e_cur = pallas_batch_mle_fold(e_cur, z_s, field=field, interpret=interpret)
            p_cur = pallas_batch_mle_fold(p_cur, z_s, field=field, interpret=interpret)
        else:
            sc_raw4 = batch_sumcheck_deg2_round_fp4(
                e_cur, p_cur, ext_field=ext_field, interpret=interpret
            )
            sc4_s: tuple[int | FP4, int | FP4, int | FP4] = tuple(  # type: ignore[assignment]
                (
                    int(sc_raw4[i, 0]) % p,
                    int(sc_raw4[i, 1]) % p,
                    int(sc_raw4[i, 2]) % p,
                    int(sc_raw4[i, 3]) % p,
                )
                for i in range(3)
            )
            batch_rounds.append(sc4_s)
            transcript.absorb_fp4(f"batch_sc_{s}", list(sc4_s))  # type: ignore[arg-type]
            z4_s = transcript.squeeze_challenge_fp4(f"batch_z_{s}")
            z_star.append(z4_s)
            e_cur = pallas_batch_mle_fold_fp4(e_cur, z4_s, ext_field=ext_field, interpret=interpret)
            p_cur = pallas_batch_mle_fold_fp4(p_cur, z4_s, ext_field=ext_field, interpret=interpret)

    claim_evals_at_z: list[int | FP4] = []
    if ext_field is None:
        p_vec = p_cur[:, 0]
        for u in range(u_count):
            claim_evals_at_z.append(int(p_vec[u]) % p)
        transcript.absorb_ints("batch_evals_z", claim_evals_at_z)  # type: ignore[arg-type]

        eta = transcript.squeeze_challenge("batch_eta")
        eta_pows = []
        cur = 1
        for _ in range(u_count):
            eta_pows.append(cur)
            cur = (cur * eta) % p
        eta_arr = jnp.asarray(eta_pows, dtype=jnp.int64)[:, None]
        c_comb = jnp.mod(
            jnp.sum(field.mul(jnp.stack(coeffs_list, axis=0), eta_arr), axis=0), p
        )
        f_comb = jnp.mod(
            jnp.sum(field.mul(jnp.stack(ldes_list, axis=0), eta_arr), axis=0), p
        )
        m_cur: jax.Array = build_monomial_table(z_star, field=field)  # type: ignore[arg-type]
        combined_eval: int | FP4 = 0
        for u in range(u_count):
            combined_eval = (int(combined_eval) + eta_pows[u] * int(claim_evals_at_z[u])) % p
        transcript.absorb_ints("batch_comb_eval", [int(combined_eval)])
    else:
        p_vec4 = p_cur[:, 0, :]
        for u in range(u_count):
            claim_evals_at_z.append(
                (
                    int(p_vec4[u, 0]) % p,
                    int(p_vec4[u, 1]) % p,
                    int(p_vec4[u, 2]) % p,
                    int(p_vec4[u, 3]) % p,
                )
            )
        transcript.absorb_fp4("batch_evals_z", claim_evals_at_z)  # type: ignore[arg-type]

        eta4 = transcript.squeeze_challenge_fp4("batch_eta")
        eta4_pows: list[FP4] = []
        cur4: FP4 = (1, 0, 0, 0)
        for _ in range(u_count):
            eta4_pows.append(cur4)
            cur4 = ext_field.scalar_mul(cur4, eta4)
        eta4_arr = jnp.asarray(eta4_pows, dtype=jnp.int64)[:, None, :]
        c_comb = jnp.mod(
            jnp.sum(
                ext_field.mul_base(eta4_arr, jnp.stack(coeffs_list, axis=0)), axis=0
            ),
            p,
        )
        f_comb = jnp.mod(
            jnp.sum(
                ext_field.mul_base(eta4_arr, jnp.stack(ldes_list, axis=0)), axis=0
            ),
            p,
        )
        m_cur = build_monomial_table_fp4(z_star, ext_field=ext_field)  # type: ignore[arg-type]
        comb4: FP4 = (0, 0, 0, 0)
        for u in range(u_count):
            term4 = ext_field.scalar_mul(eta4_pows[u], claim_evals_at_z[u])  # type: ignore[arg-type]
            comb4 = ext_field.scalar_add(comb4, term4)
        combined_eval = comb4
        transcript.absorb_fp4("batch_comb_eval", [comb4])

    # Step B: Shared Interleaved BaseFold at z_star on (c_comb, f_comb)
    bf_rounds: list[tuple[int | FP4, int | FP4, int | FP4]] = []
    fold_roots: list[tuple[int, int, int, int]] = []
    # fold_roots[0] encodes virtual combined root (or first tree root); layer 1..k-1 are folded trees
    batch_root_digest = unique_trees[0].root
    fold_roots.append(batch_root_digest)

    folded_trees: list[MerkleTree] = []
    f_cur = f_comb
    cur_coset_gen = field.generator

    for s in range(k_total):
        if ext_field is None:
            sc_s = _even_odd_sumcheck_evals_fp(c_comb, m_cur, field)
            bf_rounds.append(sc_s)
            transcript.absorb_ints(f"batch_bf_sc_{s}", list(sc_s))  # type: ignore[arg-type]
            alpha_s = transcript.squeeze_challenge(f"batch_bf_alpha_{s}")
            c_comb = _even_odd_barycentric_fold_fp(c_comb, alpha_s, field)
            m_cur = _even_odd_barycentric_fold_fp(m_cur, alpha_s, field)
            f_cur = _barycentric_fold_codeword_fp(f_cur, alpha_s, cur_coset_gen, field)
        else:
            sc4_s = _even_odd_sumcheck_evals_fp4(c_comb, m_cur, ext_field)
            bf_rounds.append(sc4_s)
            transcript.absorb_fp4(f"batch_bf_sc_{s}", list(sc4_s))  # type: ignore[arg-type]
            alpha4_s = transcript.squeeze_challenge_fp4(f"batch_bf_alpha_{s}")
            c_comb = _even_odd_barycentric_fold_fp4(c_comb, alpha4_s, ext_field)
            m_cur = _even_odd_barycentric_fold_fp4(m_cur, alpha4_s, ext_field)
            f_cur = _barycentric_fold_codeword_fp4(
                f_cur, alpha4_s, cur_coset_gen, ext_field
            )
        cur_coset_gen = (cur_coset_gen * cur_coset_gen) % p
        if s < k_total - 1:
            layer_seed = _derive_child_seed(zk_seed, "batch_bf_layer", s + 1)
            t_s = _build_antipodal_tree(
                f_cur, field=field, interpret=interpret, zk_seed=layer_seed
            )
            folded_trees.append(t_s)
            fold_roots.append(t_s.root)
            transcript.absorb_ints(f"batch_bf_root_{s + 1}", t_s.root)

    if ext_field is None:
        final_const: int | FP4 = int(f_cur[0]) % p
        if not bool(jnp.all(jnp.mod(f_cur, p) == final_const)):
            raise ValueError("Batched BaseFold prover error: final folded coset not constant.")
        transcript.absorb_ints("batch_bf_final_const", [int(final_const)])
    else:
        final_const = (
            int(f_cur[0, 0]) % p,
            int(f_cur[0, 1]) % p,
            int(f_cur[0, 2]) % p,
            int(f_cur[0, 3]) % p,
        )
        fc_arr = jnp.asarray(final_const, dtype=jnp.int64)[None, :]
        if not bool(jnp.all(jnp.mod(f_cur, p) == fc_arr)):
            raise ValueError("Batched BaseFold F_{p^4} prover error: final coset not constant.")
        transcript.absorb_fp4("batch_bf_final_const", [final_const])

    half_n0 = domain_size // 2
    pow_nonce = transcript.grind_pow(pow_bits, label=f"batch_query_k{k_total}")
    query_indices = transcript.squeeze_query_indices(
        num_queries, half_n0, label="batch_bf_query"
    )
    layer0_openings: list[list[MerkleOpening]] = []
    folded_openings: list[list[MerkleOpening]] = []
    for q_idx in query_indices:
        # Open Layer-0 once per unique Merkle tree at `q_idx % (domain_size // 2)`
        pair0 = q_idx % half_n0
        layer0_openings.append([tr.open(pair0) for tr in unique_trees])

        sub_trace: list[MerkleOpening] = []
        idx = pair0
        n_s = half_n0
        for s in range(k_total - 1):
            half_s = n_s // 2
            pair_idx = idx % half_s
            sub_trace.append(folded_trees[s].open(pair_idx))
            idx = pair_idx
            n_s = half_s
        folded_openings.append(sub_trace)

    return BatchedMultilinearOpeningProof(
        num_vars=k_total,
        blowup_factor=blowup,
        domain_size=domain_size,
        challenge_field="fp" if ext_field is None else "fp4",
        claim_evals_at_z=claim_evals_at_z,
        batch_sumcheck_round_evals=batch_rounds,
        z_star=z_star,
        combined_eval_at_z=combined_eval,
        basefold_sumcheck_round_evals=bf_rounds,
        fold_roots=fold_roots,
        final_constant=final_const,
        layer0_tree_openings=layer0_openings,
        folded_layer_openings=folded_openings,
        pow_bits=pow_bits,
        pow_nonce=pow_nonce,
    )


def verify_multilinear_batch(
    tree_roots: Sequence[tuple[int, int, int, int]],
    poly_tree_map: Sequence[tuple[int, int, int]],
    claims: Sequence[tuple[int, Sequence[int | FP4], int | FP4]],
    proof: BatchedMultilinearOpeningProof,
    transcript: FiatShamirTranscript,
    num_queries: int = 4,
    field: PrimeField = BABYBEAR,
    ext_field: QuarticExtensionField | None = None,
    interpret: bool | None = None,
    pow_bits: int | None = None,
) -> bool:
    """Verify a `BatchedMultilinearOpeningProof` across `U` polynomials and `M` claims.

    Args:
        tree_roots: Merkle roots for each unique Layer-0 tree referenced by `poly_tree_map`.
        poly_tree_map: `U` tuples `(tree_idx, col_idx, num_mask_vars)`.
        claims: `M` tuples `(poly_idx, logical_point, claimed_eval)`.
    """
    expected_mode = "fp" if ext_field is None else "fp4"
    if proof.challenge_field != expected_mode:
        return False
    if pow_bits is not None and proof.pow_bits != pow_bits:
        return False
    eff_pow = proof.pow_bits if pow_bits is None else pow_bits
    p = field.modulus
    k_total = proof.num_vars
    u_count = len(poly_tree_map)
    if u_count == 0 or not claims or not tree_roots:
        return False
    if len(proof.claim_evals_at_z) != u_count:
        return False
    if len(proof.batch_sumcheck_round_evals) != k_total or len(proof.z_star) != k_total:
        return False
    if len(proof.basefold_sumcheck_round_evals) != k_total or len(proof.fold_roots) != k_total:
        return False
    if proof.domain_size != (1 << k_total) * proof.blowup_factor:
        return False
    if proof.fold_roots[0] != tree_roots[0]:
        return False

    transcript.absorb_ints("batch_meta", [k_total, u_count, len(claims)])
    for tr_idx, col_idx, _ in poly_tree_map:
        if not (0 <= tr_idx < len(tree_roots)) or col_idx < 0:
            return False
        transcript.absorb_ints("batch_tree_root", tree_roots[tr_idx])
        transcript.absorb_ints("batch_col", [tr_idx, col_idx])

    norm_claims: list[tuple[int, list[int | FP4], int | FP4]] = []
    for u_idx, pt, val in claims:
        if not (0 <= u_idx < u_count):
            return False
        mask_vars = poly_tree_map[u_idx][2]
        npt = _normalize_eval_point(pt, ext_field, field)
        ppt = _pad_point_for_blinding(npt, mask_vars, ext_field)
        if len(ppt) != k_total:
            return False
        transcript.absorb_ints("batch_claim_u", [u_idx])
        if ext_field is None:
            v_norm: int | FP4 = int(val) % p
            transcript.absorb_ints("batch_claim_pt", ppt)  # type: ignore[arg-type]
            transcript.absorb_ints("batch_claim_val", [int(v_norm)])
        else:
            v_norm = _as_fp4_elem(val, field)
            transcript.absorb_fp4("batch_claim_pt", ppt)  # type: ignore[arg-type]
            transcript.absorb_fp4("batch_claim_val", [v_norm])
        norm_claims.append((u_idx, ppt, v_norm))

    # Step A verification: single-point reduction Sumcheck
    if ext_field is None:
        lam = transcript.squeeze_challenge("batch_lambda")
        expected_sum = 0
        cur_pow = 1
        lam_pows: list[int] = []
        for _, _, val in norm_claims:
            expected_sum = (expected_sum + cur_pow * int(val)) % p
            lam_pows.append(cur_pow)
            cur_pow = (cur_pow * lam) % p
        z_star: list[int | FP4] = []
        for s in range(k_total):
            s0, s1, s2 = (
                int(proof.batch_sumcheck_round_evals[s][0]) % p,
                int(proof.batch_sumcheck_round_evals[s][1]) % p,
                int(proof.batch_sumcheck_round_evals[s][2]) % p,
            )
            if (s0 + s1) % p != expected_sum:
                return False
            transcript.absorb_ints(f"batch_sc_{s}", [s0, s1, s2])
            z_s = transcript.squeeze_challenge(f"batch_z_{s}")
            z_star.append(z_s)
            expected_sum = field.interpolate_and_eval_small([0, 1, 2], [s0, s1, s2], z_s)
        if z_star != [int(z) % p for z in proof.z_star]:
            return False

        # Reconstruct E_u(z*) in O(M * k)
        e_at_z = [0] * u_count
        for (u_idx, ppt, _), lp in zip(norm_claims, lam_pows):
            eq_val = _eval_eq_scalar(ppt, z_star, field)  # type: ignore[arg-type]
            e_at_z[u_idx] = (e_at_z[u_idx] + lp * eq_val) % p
        rhs = 0
        for u in range(u_count):
            rhs = (rhs + e_at_z[u] * (int(proof.claim_evals_at_z[u]) % p)) % p
        if rhs != expected_sum:
            return False

        evals_norm = [int(x) % p for x in proof.claim_evals_at_z]  # type: ignore[arg-type]
        transcript.absorb_ints("batch_evals_z", evals_norm)
        eta = transcript.squeeze_challenge("batch_eta")
        eta_pows: list[int] = []
        cur = 1
        comb_expected = 0
        for u in range(u_count):
            eta_pows.append(cur)
            comb_expected = (comb_expected + cur * evals_norm[u]) % p
            cur = (cur * eta) % p
        if comb_expected != int(proof.combined_eval_at_z) % p:
            return False
        transcript.absorb_ints("batch_comb_eval", [comb_expected])
    else:
        lam4 = transcript.squeeze_challenge_fp4("batch_lambda")
        expected4: FP4 = (0, 0, 0, 0)
        cur_pow4: FP4 = (1, 0, 0, 0)
        lam4_pows: list[FP4] = []
        for _, _, val in norm_claims:
            v4 = _as_fp4_elem(val, field)
            expected4 = ext_field.scalar_add(
                expected4, ext_field.scalar_mul(cur_pow4, v4)
            )
            lam4_pows.append(cur_pow4)
            cur_pow4 = ext_field.scalar_mul(cur_pow4, lam4)
        z_star = []
        for s in range(k_total):
            s0 = _as_fp4_elem(proof.batch_sumcheck_round_evals[s][0], field)
            s1 = _as_fp4_elem(proof.batch_sumcheck_round_evals[s][1], field)
            s2 = _as_fp4_elem(proof.batch_sumcheck_round_evals[s][2], field)
            if ext_field.scalar_add(s0, s1) != expected4:
                return False
            transcript.absorb_fp4(f"batch_sc_{s}", [s0, s1, s2])
            z4_s = transcript.squeeze_challenge_fp4(f"batch_z_{s}")
            z_star.append(z4_s)
            expected4 = ext_field.scalar_interpolate_and_eval([0, 1, 2], [s0, s1, s2], z4_s)
        if z_star != [_as_fp4_elem(z, field) for z in proof.z_star]:
            return False

        e4_at_z: list[FP4] = [(0, 0, 0, 0) for _ in range(u_count)]
        for (u_idx, ppt, _), lp4 in zip(norm_claims, lam4_pows):
            eq_val4 = _eval_eq_scalar_fp4(ppt, z_star, ext_field)  # type: ignore[arg-type]
            e4_at_z[u_idx] = ext_field.scalar_add(
                e4_at_z[u_idx], ext_field.scalar_mul(lp4, eq_val4)
            )
        rhs4: FP4 = (0, 0, 0, 0)
        evals4_norm = [_as_fp4_elem(x, field) for x in proof.claim_evals_at_z]
        for u in range(u_count):
            rhs4 = ext_field.scalar_add(
                rhs4, ext_field.scalar_mul(e4_at_z[u], evals4_norm[u])
            )
        if rhs4 != expected4:
            return False

        transcript.absorb_fp4("batch_evals_z", evals4_norm)
        eta4 = transcript.squeeze_challenge_fp4("batch_eta")
        eta4_pows: list[FP4] = []
        cur4: FP4 = (1, 0, 0, 0)
        comb4_expected: FP4 = (0, 0, 0, 0)
        for u in range(u_count):
            eta4_pows.append(cur4)
            comb4_expected = ext_field.scalar_add(
                comb4_expected, ext_field.scalar_mul(cur4, evals4_norm[u])
            )
            cur4 = ext_field.scalar_mul(cur4, eta4)
        if comb4_expected != _as_fp4_elem(proof.combined_eval_at_z, field):
            return False
        transcript.absorb_fp4("batch_comb_eval", [comb4_expected])

    # Step B verification: Interleaved BaseFold Sumcheck at z_star
    alphas: list[int | FP4] = []
    for s in range(k_total):
        if ext_field is None:
            sc_s = [int(x) % p for x in proof.basefold_sumcheck_round_evals[s]]  # type: ignore[arg-type]
            transcript.absorb_ints(f"batch_bf_sc_{s}", sc_s)
            alphas.append(transcript.squeeze_challenge(f"batch_bf_alpha_{s}"))
        else:
            sc4_s = [_as_fp4_elem(x, field) for x in proof.basefold_sumcheck_round_evals[s]]
            transcript.absorb_fp4(f"batch_bf_sc_{s}", sc4_s)
            alphas.append(transcript.squeeze_challenge_fp4(f"batch_bf_alpha_{s}"))
        if s < k_total - 1:
            transcript.absorb_ints(f"batch_bf_root_{s + 1}", proof.fold_roots[s + 1])

    if ext_field is None:
        transcript.absorb_ints("batch_bf_final_const", [int(proof.final_constant) % p])  # type: ignore[arg-type]
    else:
        transcript.absorb_fp4("batch_bf_final_const", [_as_fp4_elem(proof.final_constant, field)])

    ok_bf, _ = _verify_basefold_folding_layers(
        padded_point=z_star,
        evaluation=proof.combined_eval_at_z,
        sumcheck_round_evals=proof.basefold_sumcheck_round_evals,
        fold_roots=proof.fold_roots,
        final_constant=proof.final_constant,
        alphas=alphas,
        num_vars=k_total,
        domain_size=proof.domain_size,
        ext_field=ext_field,
        field=field,
    )
    if not ok_bf:
        return False

    half_n0 = proof.domain_size // 2
    if not transcript.verify_pow(proof.pow_nonce, eff_pow, label=f"batch_query_k{k_total}"):
        return False
    expected_queries = transcript.squeeze_query_indices(
        num_queries, half_n0, label="batch_bf_query"
    )
    if (
        len(proof.layer0_tree_openings) != len(expected_queries)
        or len(proof.folded_layer_openings) != len(expected_queries)
    ):
        return False

    inv_2 = pow(2, p - 2, p)
    for l0_ops, sub_trace, q_idx in zip(
        proof.layer0_tree_openings, proof.folded_layer_openings, expected_queries
    ):
        if len(l0_ops) != len(tree_roots) or len(sub_trace) != max(0, k_total - 1):
            return False
        pair0 = q_idx % half_n0
        for t_idx, op in enumerate(l0_ops):
            if op.index != pair0 or len(op.leaf_value) < 2:
                return False
            if not verify_merkle_opening(
                tree_roots[t_idx], op, field=field, interpret=interpret
            ):
                return False

        # Reconstruct combined Layer-0 antipodal evaluations from authenticated leaves
        omega_0 = field.root_of_unity(proof.domain_size)
        x_0i = (field.generator * pow(omega_0, pair0, p)) % p
        two_x0_inv = pow((2 * x_0i) % p, p - 2, p)

        if ext_field is None:
            f0_plus = 0
            f0_minus = 0
            for u, (t_idx, col_idx, _) in enumerate(poly_tree_map):
                leaf = l0_ops[t_idx].leaf_value
                if 2 * col_idx + 1 >= len(leaf):
                    return False
                ep = eta_pows[u]
                f0_plus = (f0_plus + ep * leaf[2 * col_idx]) % p
                f0_minus = (f0_minus + ep * leaf[2 * col_idx + 1]) % p
            f_even0 = ((f0_plus + f0_minus) * inv_2) % p
            f_odd0 = ((f0_plus - f0_minus) * two_x0_inv) % p
            alpha0 = int(alphas[0]) % p
            folded0_fp = (f_even0 + alpha0 * (f_odd0 - f_even0)) % p
            if k_total == 1:
                if folded0_fp != int(proof.final_constant) % p:
                    return False
                continue
            next0 = sub_trace[0]
            next_half0 = half_n0 // 2
            br0 = 0 if pair0 < next_half0 else 1
            if len(next0.leaf_value) < 2 or next0.leaf_value[br0] % p != folded0_fp:
                return False
        else:
            f0_p4: list[int] = [0, 0, 0, 0]
            f0_m4: list[int] = [0, 0, 0, 0]
            for u, (t_idx, col_idx, _) in enumerate(poly_tree_map):
                leaf = l0_ops[t_idx].leaf_value
                if 2 * col_idx + 1 >= len(leaf):
                    return False
                lp_val = leaf[2 * col_idx] % p
                lm_val = leaf[2 * col_idx + 1] % p
                ep4 = eta4_pows[u]
                for c in range(4):
                    f0_p4[c] = (f0_p4[c] + ep4[c] * lp_val) % p
                    f0_m4[c] = (f0_m4[c] + ep4[c] * lm_val) % p
            fp4_t = (f0_p4[0], f0_p4[1], f0_p4[2], f0_p4[3])
            fm4_t = (f0_m4[0], f0_m4[1], f0_m4[2], f0_m4[3])
            f_even4 = ext_field.scalar_mul_base(ext_field.scalar_add(fp4_t, fm4_t), inv_2)
            f_odd4 = ext_field.scalar_mul_base(ext_field.scalar_sub(fp4_t, fm4_t), two_x0_inv)
            alpha0_4 = _as_fp4_elem(alphas[0], field)
            folded0_4 = ext_field.scalar_add(
                f_even4, ext_field.scalar_mul(ext_field.scalar_sub(f_odd4, f_even4), alpha0_4)
            )
            if k_total == 1:
                if folded0_4 != _as_fp4_elem(proof.final_constant, field):
                    return False
                continue
            next0 = sub_trace[0]
            next_half0 = half_n0 // 2
            br0 = 0 if pair0 < next_half0 else 4
            if len(next0.leaf_value) < 8:
                return False
            next0_val = (
                next0.leaf_value[br0] % p,
                next0.leaf_value[br0 + 1] % p,
                next0.leaf_value[br0 + 2] % p,
                next0.leaf_value[br0 + 3] % p,
            )
            if next0_val != folded0_4:
                return False

        # Verify folded layers s = 1 .. k_total - 1
        idx = pair0
        n_s = half_n0
        coset_gen = (field.generator * field.generator) % p
        for s_rel, open_s in enumerate(sub_trace):
            s = s_rel + 1
            half_s = n_s // 2
            pair_idx = idx % half_s
            next_leaf = sub_trace[s_rel + 1].leaf_value if s < k_total - 1 else None
            if not _verify_fold_step(
                open_s=open_s,
                next_leaf=next_leaf,
                root_s=proof.fold_roots[s],
                pair_idx=pair_idx,
                next_pair_half=half_s // 2,
                n_s=n_s,
                coset_gen=coset_gen,
                alpha=alphas[s],
                final_constant=proof.final_constant,
                is_layer0_base=False,
                ext_field=ext_field,
                field=field,
                interpret=interpret,
            ):
                return False

            idx = pair_idx
            n_s = half_s
            coset_gen = (coset_gen * coset_gen) % p

    return True
