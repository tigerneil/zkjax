"""LogUp (Logarithmic Derivative Lookup & Range Arguments) with sparse O(nnz) multiplicities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import jax
import jax.numpy as jnp
import numpy as np

from zkjax.fiat_shamir import FiatShamirTranscript
from zkjax.field import DEFAULT_FIELD, FP4, PrimeField, QuarticExtensionField
from zkjax.pallas_kernels.common import next_power_of_two
from zkjax.pallas_kernels.sumcheck_kernels import (
    build_eq_table,
    build_eq_table_fp4,
    evaluate_mle,
    evaluate_mle_scalar_fp4,
)
from zkjax.pcs.fri import (
    MultilinearCommitment,
    MultilinearOpeningProof,
    _derive_child_seed,
    commit_multilinear,
    open_multilinear,
    verify_multilinear_opening,
)
from zkjax.proofs.sumcheck import (
    SumcheckTripleProof,
    prove_sumcheck_triple,
    prove_sumcheck_triple_fp4,
    verify_sumcheck_triple,
    verify_sumcheck_triple_fp4,
)
from zkjax.quantization import QuantConfig


@dataclass(frozen=True)
class LogUpActivationProof:
    """Sparse O(nnz) non-interactive LogUp proof for `y_i = activation(x_i)`."""

    activation_kind: str
    num_elements: int
    padded_size: int
    nonzero_multiplicities: list[tuple[int, int]]
    h_commitment: MultilinearCommitment
    witness_sum: int | FP4
    reciprocal_sumcheck: SumcheckTripleProof
    h_opening_at_sc: MultilinearOpeningProof
    h_opening_at_half: MultilinearOpeningProof
    x_eval_at_sc: int | FP4
    y_eval_at_sc: int | FP4
    sc_point: list[int | FP4]


@dataclass(frozen=True)
class LogUpRangeProof:
    """Sparse O(nnz) non-interactive LogUp proof that `v_i in [low, high]`."""

    low: int
    high: int
    padded_size: int
    nonzero_multiplicities: list[tuple[int, int]]
    h_commitment: MultilinearCommitment
    witness_sum: int | FP4
    reciprocal_sumcheck: SumcheckTripleProof
    h_opening_at_sc: MultilinearOpeningProof
    h_opening_at_half: MultilinearOpeningProof
    v_eval_at_sc: int | FP4
    sc_point: list[int | FP4]


@dataclass(frozen=True)
class DeferredLogUpProof:
    """LogUp proof whose `h` column commitments and openings live in Phase-2/4 batched PCS."""

    kind: str  # activation name or "__range__"
    padded_size: int
    nonzero_multiplicities: list[tuple[int, int]]
    witness_sum: int | FP4
    reciprocal_sumcheck: SumcheckTripleProof
    sc_point: list[int | FP4]
    val_evals_at_sc: list[int | FP4]  # [x_eval, y_eval] for act or [v_eval] for range
    h_col_evals_at_sc: list[int | FP4]  # length 1 (F_p) or 4 (F_{p^4})
    h_col_evals_at_half: list[int | FP4]
    low: int = 0
    high: int = 0


def compute_sparse_act_multiplicities(
    x_pad: jax.Array, quant_config: QuantConfig
) -> list[tuple[int, int]]:
    """Compute sorted sparse `(table_idx, count)` pairs for activation inputs."""
    x_signed = np.asarray(quant_config.field.to_signed(x_pad), dtype=np.int64)
    if bool(np.any((x_signed < quant_config.min_int) | (x_signed > quant_config.max_int))):
        raise ValueError(
            f"Activation input out of QuantConfig range [{quant_config.min_int}, {quant_config.max_int}]."
        )
    indices = x_signed - quant_config.min_int
    uniq, counts = np.unique(indices, return_counts=True)
    return [(int(i), int(c)) for i, c in zip(uniq, counts)]


def compute_sparse_range_multiplicities(
    v_pad: jax.Array, low: int, high: int, field: PrimeField
) -> list[tuple[int, int]]:
    """Compute sorted sparse `(offset_idx, count)` pairs for bounded integers `[low, high]`."""
    v_signed = np.asarray(field.to_signed(v_pad), dtype=np.int64)
    if bool(np.any((v_signed < low) | (v_signed > high))):
        raise ValueError(f"Range lookup witness contains values outside [{low}, {high}].")
    indices = v_signed - low
    uniq, counts = np.unique(indices, return_counts=True)
    return [(int(i), int(c)) for i, c in zip(uniq, counts)]


def _avoid_range_collision_fp(gamma: int, low: int, high: int, modulus: int) -> int:
    half_p = modulus // 2
    g = int(gamma) % modulus
    while True:
        g_signed = g if g <= half_p else g - modulus
        if not (low <= g_signed <= high):
            return g
        g = (g + 1) % modulus


def _avoid_range_collision_fp4(
    gamma: FP4, low: int, high: int, field: PrimeField
) -> FP4:
    p = field.modulus
    g0, g1, g2, g3 = gamma[0] % p, gamma[1] % p, gamma[2] % p, gamma[3] % p
    if g1 != 0 or g2 != 0 or g3 != 0:
        return (g0, g1, g2, g3)
    return (_avoid_range_collision_fp(g0, low, high, p), 0, 0, 0)


def resolve_act_gamma(
    nonzero_mults: Sequence[tuple[int, int]],
    table_in: np.ndarray | jax.Array,
    table_out: np.ndarray | jax.Array,
    beta: int | FP4,
    gamma: int | FP4,
    field: PrimeField,
    ext_field: QuarticExtensionField | None = None,
) -> int | FP4:
    """Deterministically shift `gamma` away from all active `t_in + beta * t_out` in O(nnz)."""
    p = field.modulus
    if ext_field is None:
        bt = int(beta) % p  # type: ignore[arg-type]
        gm = int(gamma) % p  # type: ignore[arg-type]
        forbidden = {
            (int(table_in[idx]) + bt * int(table_out[idx])) % p
            for idx, _ in nonzero_mults
        }
        while gm in forbidden:
            gm = (gm + 1) % p
        return gm

    b4 = (int(beta[0]) % p, int(beta[1]) % p, int(beta[2]) % p, int(beta[3]) % p)  # type: ignore[index]
    g4 = (int(gamma[0]) % p, int(gamma[1]) % p, int(gamma[2]) % p, int(gamma[3]) % p)  # type: ignore[index]
    forbidden4: set[FP4] = set()
    for idx, _ in nonzero_mults:
        tx = int(table_in[idx]) % p
        ty = int(table_out[idx]) % p
        tau = ((tx + b4[0] * ty) % p, (b4[1] * ty) % p, (b4[2] * ty) % p, (b4[3] * ty) % p)
        forbidden4.add(tau)
    while g4 in forbidden4:
        g4 = ((g4[0] + 1) % p, g4[1], g4[2], g4[3])
    return g4


def verify_sparse_act_table_sum(
    nonzero_mults: Sequence[tuple[int, int]],
    padded_size: int,
    activation_kind: str,
    quant_config: QuantConfig,
    beta: int | FP4,
    gamma: int | FP4,
    ext_field: QuarticExtensionField | None = None,
) -> tuple[bool, int | FP4, int | FP4]:
    """Validate sparse activation multiplicities and compute table sum in O(nnz)."""
    field = quant_config.field
    p = field.modulus
    table_in, table_out = quant_config.build_activation_table(activation_kind)
    t_in_np = np.asarray(table_in, dtype=np.int64)
    t_out_np = np.asarray(table_out, dtype=np.int64)
    table_size = int(t_in_np.shape[0])

    prev_idx = -1
    total_cnt = 0
    for idx, cnt in nonzero_mults:
        if idx <= prev_idx or idx < 0 or idx >= table_size or cnt <= 0:
            return False, 0, gamma
        prev_idx = idx
        total_cnt += cnt
    if total_cnt != padded_size:
        return False, 0, gamma

    safe_gamma = resolve_act_gamma(
        nonzero_mults, t_in_np, t_out_np, beta, gamma, field, ext_field
    )
    if ext_field is None:
        bt = int(beta) % p  # type: ignore[arg-type]
        gm = int(safe_gamma) % p  # type: ignore[arg-type]
        acc = 0
        for idx, cnt in nonzero_mults:
            tau = (int(t_in_np[idx]) + bt * int(t_out_np[idx])) % p
            denom = (gm - tau) % p
            if denom == 0:
                return False, 0, gm
            inv_d = pow(denom, p - 2, p)
            acc = (acc + cnt * inv_d) % p
        return True, acc, gm

    b4 = beta  # type: ignore[assignment]
    g4 = safe_gamma  # type: ignore[assignment]
    acc4: FP4 = (0, 0, 0, 0)
    for idx, cnt in nonzero_mults:
        tx = int(t_in_np[idx]) % p
        ty = int(t_out_np[idx]) % p
        tau4: FP4 = (
            (tx + b4[0] * ty) % p,
            (b4[1] * ty) % p,
            (b4[2] * ty) % p,
            (b4[3] * ty) % p,
        )
        denom4 = ext_field.scalar_sub(g4, tau4)
        if denom4 == (0, 0, 0, 0):
            return False, (0, 0, 0, 0), g4
        inv_d4 = ext_field.scalar_inv(denom4)
        acc4 = ext_field.scalar_add(acc4, ext_field.scalar_mul_base(inv_d4, cnt))
    return True, acc4, g4


def verify_sparse_range_table_sum(
    nonzero_mults: Sequence[tuple[int, int]],
    low: int,
    high: int,
    padded_size: int,
    gamma: int | FP4,
    field: PrimeField,
    ext_field: QuarticExtensionField | None = None,
) -> tuple[bool, int | FP4, int | FP4]:
    """Validate sparse range multiplicities and compute table sum in O(nnz)."""
    if high < low or padded_size < 2 or (padded_size & (padded_size - 1)) != 0:
        return False, 0, gamma
    table_size = high - low + 1
    prev_idx = -1
    total_cnt = 0
    for idx, cnt in nonzero_mults:
        if idx <= prev_idx or idx < 0 or idx >= table_size or cnt <= 0:
            return False, 0, gamma
        prev_idx = idx
        total_cnt += cnt
    if total_cnt != padded_size:
        return False, 0, gamma

    p = field.modulus
    if ext_field is None:
        gm = _avoid_range_collision_fp(int(gamma), low, high, p)  # type: ignore[arg-type]
        acc = 0
        for idx, cnt in nonzero_mults:
            t_val = (low + idx) % p
            denom = (gm - t_val) % p
            if denom == 0:
                return False, 0, gm
            acc = (acc + cnt * pow(denom, p - 2, p)) % p
        return True, acc, gm

    g4 = _avoid_range_collision_fp4(gamma, low, high, field)  # type: ignore[arg-type]
    acc4: FP4 = (0, 0, 0, 0)
    for idx, cnt in nonzero_mults:
        t_val = (low + idx) % p
        denom4 = ((g4[0] - t_val) % p, g4[1], g4[2], g4[3])
        if denom4 == (0, 0, 0, 0):
            return False, (0, 0, 0, 0), g4
        inv_d4 = ext_field.scalar_inv(denom4)
        acc4 = ext_field.scalar_add(acc4, ext_field.scalar_mul_base(inv_d4, cnt))
    return True, acc4, g4


def compute_logup_act_reciprocals(
    x_pad: jax.Array,
    y_pad: jax.Array,
    beta: int | FP4,
    gamma: int | FP4,
    field: PrimeField,
    ext_field: QuarticExtensionField | None = None,
) -> tuple[jax.Array, jax.Array, int | FP4]:
    """Compute `(h, denom_w, witness_sum)` for `(x_pad, y_pad)` over F_p or F_{p^4}."""
    p = field.modulus
    if ext_field is None:
        w = field.add(x_pad, field.mul(int(beta), y_pad))  # type: ignore[arg-type]
        denom_w = field.sub(int(gamma), w)  # type: ignore[arg-type]
        h = field.inv(denom_w)
        w_sum = int(jnp.mod(jnp.sum(h), p))
        return h, denom_w, w_sum

    b4 = jnp.asarray(beta, dtype=jnp.int64)[None, :]
    g4 = jnp.asarray(gamma, dtype=jnp.int64)[None, :]
    w4 = ext_field.add(ext_field.embed_base(x_pad), ext_field.mul_base(b4, y_pad))
    denom4 = ext_field.sub(g4, w4)
    h4 = ext_field.inv(denom4)
    sum_vec = jnp.mod(jnp.sum(h4, axis=0), p)
    w_sum4: FP4 = (
        int(sum_vec[0]) % p,
        int(sum_vec[1]) % p,
        int(sum_vec[2]) % p,
        int(sum_vec[3]) % p,
    )
    return h4, denom4, w_sum4


def compute_logup_range_reciprocals(
    v_pad: jax.Array,
    gamma: int | FP4,
    field: PrimeField,
    ext_field: QuarticExtensionField | None = None,
) -> tuple[jax.Array, jax.Array, int | FP4]:
    """Compute `(h, denom_v, witness_sum)` for range vector `v_pad` over F_p or F_{p^4}."""
    p = field.modulus
    if ext_field is None:
        denom_v = field.sub(int(gamma), v_pad)  # type: ignore[arg-type]
        h = field.inv(denom_v)
        return h, denom_v, int(jnp.mod(jnp.sum(h), p))

    g4 = jnp.asarray(gamma, dtype=jnp.int64)[None, :]
    denom4 = ext_field.sub(g4, ext_field.embed_base(v_pad))
    h4 = ext_field.inv(denom4)
    sum_vec = jnp.mod(jnp.sum(h4, axis=0), p)
    w_sum4: FP4 = (
        int(sum_vec[0]) % p,
        int(sum_vec[1]) % p,
        int(sum_vec[2]) % p,
        int(sum_vec[3]) % p,
    )
    return h4, denom4, w_sum4


def _eq_eval_scalar(
    rho: Sequence[int | FP4],
    chals: Sequence[int | FP4],
    field: PrimeField,
    ext_field: QuarticExtensionField | None,
) -> int | FP4:
    p = field.modulus
    if ext_field is None:
        acc = 1
        for ri, ci in zip(rho, chals):
            r_i, c_i = int(ri) % p, int(ci) % p
            term = (r_i * c_i + (1 - r_i) * (1 - c_i)) % p
            acc = (acc * term) % p
        return acc
    one4: FP4 = (1, 0, 0, 0)
    acc4: FP4 = (1, 0, 0, 0)
    for ri, ci in zip(rho, chals):
        r4 = tuple(int(x) % p for x in ri)  # type: ignore[union-attr]
        c4 = tuple(int(x) % p for x in ci)  # type: ignore[union-attr]
        term = ext_field.scalar_add(
            ext_field.scalar_mul(r4, c4),  # type: ignore[arg-type]
            ext_field.scalar_mul(
                ext_field.scalar_sub(one4, r4),  # type: ignore[arg-type]
                ext_field.scalar_sub(one4, c4),  # type: ignore[arg-type]
            ),
        )
        acc4 = ext_field.scalar_mul(acc4, term)
    return acc4


def prove_activation_lookup(
    x_field: jax.Array,
    y_field: jax.Array,
    activation_kind: str,
    quant_config: QuantConfig,
    transcript: FiatShamirTranscript,
    num_queries: int = 4,
    interpret: bool | None = None,
    zk_seed: int | None = None,
    ext_field: QuarticExtensionField | None = None,
) -> LogUpActivationProof:
    """Prove via sparse LogUp + Sumcheck that every `(x_i, y_i)` is in `activation_kind`."""
    field = quant_config.field
    x_flat = field.to_field(x_field).reshape(-1)
    y_flat = field.to_field(y_field).reshape(-1)
    n_orig = x_flat.shape[0]
    n_pad = max(2, next_power_of_two(n_orig))

    table_in, table_out = quant_config.build_activation_table(activation_kind)
    zero_idx = 0 - quant_config.min_int
    act_zero = int(table_out[zero_idx])
    if n_orig < n_pad:
        pad_len = n_pad - n_orig
        x_pad = jnp.pad(x_flat, (0, pad_len), constant_values=0)
        y_pad = jnp.pad(y_flat, (0, pad_len), constant_values=act_zero)
    else:
        x_pad = x_flat
        y_pad = y_flat

    nonzero_mults = compute_sparse_act_multiplicities(x_pad, quant_config)
    flat_mult = [v for pair in nonzero_mults for v in pair]

    transcript.absorb_bytes("logup_kind", activation_kind.encode("utf-8"))
    transcript.absorb_ints("logup_sparse_mult", flat_mult)

    if ext_field is None:
        beta: int | FP4 = transcript.squeeze_challenge("logup_beta")
        gamma: int | FP4 = transcript.squeeze_challenge("logup_gamma")
    else:
        beta = transcript.squeeze_challenge_fp4("logup_beta")
        gamma = transcript.squeeze_challenge_fp4("logup_gamma")

    gamma = resolve_act_gamma(
        nonzero_mults,
        np.asarray(table_in, dtype=np.int64),
        np.asarray(table_out, dtype=np.int64),
        beta,
        gamma,
        field,
        ext_field,
    )
    h, denom_w, witness_sum = compute_logup_act_reciprocals(
        x_pad, y_pad, beta, gamma, field, ext_field
    )

    # Commit base-field h (standalone always base field unless called with ext_field=None;
    # full F_{p^4} h columns use batched mode in gkr.py; here if ext_field is set we use F_p h via F_p path)
    if ext_field is not None:
        raise ValueError(
            "Standalone `prove_activation_lookup` commits single F_p h; use batched GKR for F_{p^4}."
        )
    h_seed = _derive_child_seed(zk_seed, f"logup_act_{activation_kind}", 0)
    h_state = commit_multilinear(h, field=field, interpret=interpret, zk_seed=h_seed)
    transcript.absorb_ints("logup_h_root", h_state.commitment.hypercube_root)
    transcript.absorb_ints("logup_witness_sum", [int(witness_sum)])

    num_vars = n_pad.bit_length() - 1
    rho = transcript.squeeze_challenges(num_vars, label="logup_rho")
    eq_rho = build_eq_table(rho, field=field)

    sc_proof = prove_sumcheck_triple(
        eq_rho, h, denom_w, transcript=transcript, field=field, interpret=interpret
    )
    sc_point = sc_proof.challenges

    x_eval = evaluate_mle(x_pad, sc_point, field=field, interpret=interpret)
    y_eval = evaluate_mle(y_pad, sc_point, field=field, interpret=interpret)
    transcript.absorb_ints("logup_xy_evals", [x_eval, y_eval])

    h_opening_at_sc = open_multilinear(
        h_state,
        sc_point,
        transcript=transcript,
        num_queries=num_queries,
        field=field,
        interpret=interpret,
    )
    inv_2 = pow(2, field.modulus - 2, field.modulus)
    half_point = [inv_2] * num_vars
    h_opening_at_half = open_multilinear(
        h_state,
        half_point,
        transcript=transcript,
        num_queries=num_queries,
        field=field,
        interpret=interpret,
    )

    return LogUpActivationProof(
        activation_kind=activation_kind,
        num_elements=n_orig,
        padded_size=n_pad,
        nonzero_multiplicities=nonzero_mults,
        h_commitment=h_state.commitment,
        witness_sum=witness_sum,
        reciprocal_sumcheck=sc_proof,
        h_opening_at_sc=h_opening_at_sc,
        h_opening_at_half=h_opening_at_half,
        x_eval_at_sc=x_eval,
        y_eval_at_sc=y_eval,
        sc_point=sc_point,
    )


def verify_activation_lookup(
    proof: LogUpActivationProof,
    quant_config: QuantConfig,
    transcript: FiatShamirTranscript,
    num_queries: int = 4,
    interpret: bool | None = None,
) -> bool:
    """Verify a sparse O(nnz) LogUp activation lookup proof."""
    field = quant_config.field
    p = field.modulus
    flat_mult = [v for pair in proof.nonzero_multiplicities for v in pair]
    transcript.absorb_bytes("logup_kind", proof.activation_kind.encode("utf-8"))
    transcript.absorb_ints("logup_sparse_mult", flat_mult)

    beta = transcript.squeeze_challenge("logup_beta")
    gamma = transcript.squeeze_challenge("logup_gamma")

    ok_t, table_sum, safe_gamma = verify_sparse_act_table_sum(
        proof.nonzero_multiplicities,
        proof.padded_size,
        proof.activation_kind,
        quant_config,
        beta,
        gamma,
        ext_field=None,
    )
    if not ok_t or (int(proof.witness_sum) % p) != int(table_sum):
        return False

    transcript.absorb_ints("logup_h_root", proof.h_commitment.hypercube_root)
    transcript.absorb_ints("logup_witness_sum", [int(proof.witness_sum)])

    num_vars = proof.padded_size.bit_length() - 1
    rho = transcript.squeeze_challenges(num_vars, label="logup_rho")
    if (int(proof.reciprocal_sumcheck.claimed_sum) % p) != 1:
        return False

    ok_sc, chals = verify_sumcheck_triple(
        proof.reciprocal_sumcheck, num_vars=num_vars, transcript=transcript, field=field
    )
    if not ok_sc or chals != proof.sc_point:
        return False

    eq_val = _eq_eval_scalar(rho, chals, field, None)
    if (int(proof.reciprocal_sumcheck.final_e) % p) != int(eq_val):
        return False

    x_ev = int(proof.x_eval_at_sc) % p  # type: ignore[arg-type]
    y_ev = int(proof.y_eval_at_sc) % p  # type: ignore[arg-type]
    transcript.absorb_ints("logup_xy_evals", [x_ev, y_ev])
    expected_denom = (int(safe_gamma) - (x_ev + beta * y_ev)) % p
    if (int(proof.reciprocal_sumcheck.final_b) % p) != expected_denom:
        return False

    if (int(proof.h_opening_at_sc.evaluation) % p) != (
        int(proof.reciprocal_sumcheck.final_a) % p
    ):
        return False

    if not verify_multilinear_opening(
        proof.h_commitment,
        proof.h_opening_at_sc,
        transcript=transcript,
        num_queries=num_queries,
        field=field,
        interpret=interpret,
    ):
        return False

    inv_2 = pow(2, p - 2, p)
    half_point = [inv_2] * num_vars
    if proof.h_opening_at_half.point != half_point:
        return False
    if (int(proof.h_opening_at_half.evaluation) * proof.padded_size) % p != (
        int(proof.witness_sum) % p
    ):
        return False

    return verify_multilinear_opening(
        proof.h_commitment,
        proof.h_opening_at_half,
        transcript=transcript,
        num_queries=num_queries,
        field=field,
        interpret=interpret,
    )


def prove_range_lookup(
    values_field: jax.Array,
    low: int,
    high: int,
    transcript: FiatShamirTranscript,
    field: PrimeField = DEFAULT_FIELD,
    num_queries: int = 4,
    interpret: bool | None = None,
    zk_seed: int | None = None,
) -> LogUpRangeProof:
    """Prove via sparse 1D LogUp + Sumcheck that every entry lies in `[low, high]`."""
    if high < low:
        raise ValueError(f"Invalid range [{low}, {high}]")
    v_flat = field.to_field(values_field).reshape(-1)
    n_orig = v_flat.shape[0]
    n_pad = max(2, next_power_of_two(n_orig))
    pad_val = 0 if (low <= 0 <= high) else (low % field.modulus)
    v_pad = (
        jnp.pad(v_flat, (0, n_pad - n_orig), constant_values=pad_val)
        if n_orig < n_pad
        else v_flat
    )

    nonzero_mults = compute_sparse_range_multiplicities(v_pad, low, high, field)
    flat_mult = [x for pair in nonzero_mults for x in pair]

    transcript.absorb_ints("range_bounds", [low, high, n_pad])
    transcript.absorb_ints("range_sparse_mult", flat_mult)

    gamma = transcript.squeeze_challenge("range_gamma")
    gamma = _avoid_range_collision_fp(gamma, low, high, field.modulus)

    h, denom_v, witness_sum = compute_logup_range_reciprocals(v_pad, gamma, field, None)
    h_seed = _derive_child_seed(zk_seed, f"logup_range_{low}_{high}", 0)
    h_state = commit_multilinear(h, field=field, interpret=interpret, zk_seed=h_seed)
    transcript.absorb_ints("range_h_root", h_state.commitment.hypercube_root)
    transcript.absorb_ints("range_witness_sum", [int(witness_sum)])

    num_vars = n_pad.bit_length() - 1
    rho = transcript.squeeze_challenges(num_vars, label="range_rho")
    eq_rho = build_eq_table(rho, field=field)

    sc_proof = prove_sumcheck_triple(
        eq_rho, h, denom_v, transcript=transcript, field=field, interpret=interpret
    )
    sc_point = sc_proof.challenges
    v_eval = evaluate_mle(v_pad, sc_point, field=field, interpret=interpret)
    transcript.absorb_ints("range_v_eval", [v_eval])

    h_opening_at_sc = open_multilinear(
        h_state,
        sc_point,
        transcript=transcript,
        num_queries=num_queries,
        field=field,
        interpret=interpret,
    )
    inv_2 = pow(2, field.modulus - 2, field.modulus)
    half_point = [inv_2] * num_vars
    h_opening_at_half = open_multilinear(
        h_state,
        half_point,
        transcript=transcript,
        num_queries=num_queries,
        field=field,
        interpret=interpret,
    )

    return LogUpRangeProof(
        low=low,
        high=high,
        padded_size=n_pad,
        nonzero_multiplicities=nonzero_mults,
        h_commitment=h_state.commitment,
        witness_sum=witness_sum,
        reciprocal_sumcheck=sc_proof,
        h_opening_at_sc=h_opening_at_sc,
        h_opening_at_half=h_opening_at_half,
        v_eval_at_sc=v_eval,
        sc_point=sc_point,
    )


def verify_range_lookup(
    proof: LogUpRangeProof,
    expected_low: int,
    expected_high: int,
    transcript: FiatShamirTranscript,
    field: PrimeField = DEFAULT_FIELD,
    num_queries: int = 4,
    interpret: bool | None = None,
) -> bool:
    """Verify a sparse 1D LogUp range proof."""
    if proof.low != expected_low or proof.high != expected_high:
        return False
    p = field.modulus
    flat_mult = [x for pair in proof.nonzero_multiplicities for x in pair]
    transcript.absorb_ints("range_bounds", [proof.low, proof.high, proof.padded_size])
    transcript.absorb_ints("range_sparse_mult", flat_mult)

    gamma = transcript.squeeze_challenge("range_gamma")
    ok_t, table_sum, safe_gamma = verify_sparse_range_table_sum(
        proof.nonzero_multiplicities,
        expected_low,
        expected_high,
        proof.padded_size,
        gamma,
        field,
        ext_field=None,
    )
    if not ok_t or (int(proof.witness_sum) % p) != int(table_sum):
        return False

    transcript.absorb_ints("range_h_root", proof.h_commitment.hypercube_root)
    transcript.absorb_ints("range_witness_sum", [int(proof.witness_sum)])

    num_vars = proof.padded_size.bit_length() - 1
    rho = transcript.squeeze_challenges(num_vars, label="range_rho")
    if (int(proof.reciprocal_sumcheck.claimed_sum) % p) != 1:
        return False

    ok_sc, chals = verify_sumcheck_triple(
        proof.reciprocal_sumcheck, num_vars=num_vars, transcript=transcript, field=field
    )
    if not ok_sc or chals != proof.sc_point:
        return False

    eq_val = _eq_eval_scalar(rho, chals, field, None)
    if (int(proof.reciprocal_sumcheck.final_e) % p) != int(eq_val):
        return False

    v_ev = int(proof.v_eval_at_sc) % p  # type: ignore[arg-type]
    transcript.absorb_ints("range_v_eval", [v_ev])
    expected_denom = (int(safe_gamma) - v_ev) % p
    if (int(proof.reciprocal_sumcheck.final_b) % p) != expected_denom:
        return False

    if (int(proof.h_opening_at_sc.evaluation) % p) != (
        int(proof.reciprocal_sumcheck.final_a) % p
    ):
        return False

    if not verify_multilinear_opening(
        proof.h_commitment,
        proof.h_opening_at_sc,
        transcript=transcript,
        num_queries=num_queries,
        field=field,
        interpret=interpret,
    ):
        return False

    inv_2 = pow(2, p - 2, p)
    half_point = [inv_2] * num_vars
    if proof.h_opening_at_half.point != half_point:
        return False
    if (int(proof.h_opening_at_half.evaluation) * proof.padded_size) % p != (
        int(proof.witness_sum) % p
    ):
        return False

    return verify_multilinear_opening(
        proof.h_commitment,
        proof.h_opening_at_half,
        transcript=transcript,
        num_queries=num_queries,
        field=field,
        interpret=interpret,
    )


def prove_deferred_logup_sumcheck(
    kind: str,
    padded_size: int,
    nonzero_mults: list[tuple[int, int]],
    witness_sum: int | FP4,
    h_array: jax.Array,
    h_cols: Sequence[jax.Array],
    denom_array: jax.Array,
    val_eval_fn,
    transcript: FiatShamirTranscript,
    field: PrimeField,
    ext_field: QuarticExtensionField | None = None,
    interpret: bool | None = None,
    low: int = 0,
    high: int = 0,
    label_prefix: str = "dlogup",
) -> DeferredLogUpProof:
    """Run degree-3 reciprocal Sumcheck and record deferred PCS claims on `h_cols`."""
    p = field.modulus
    num_vars = padded_size.bit_length() - 1
    inv_2 = pow(2, p - 2, p)

    if ext_field is None:
        rho = transcript.squeeze_challenges(num_vars, label=f"{label_prefix}_rho")
        eq_rho = build_eq_table(rho, field=field)
        sc_proof = prove_sumcheck_triple(
            eq_rho, h_array, denom_array, transcript=transcript, field=field, interpret=interpret
        )
        sc_pt = sc_proof.challenges
        val_evals = val_eval_fn(sc_pt)
        transcript.absorb_ints(f"{label_prefix}_vals", [int(v) % p for v in val_evals])
        half_pt = [inv_2] * num_vars
        h_sc = [evaluate_mle(col, sc_pt, field=field, interpret=interpret) for col in h_cols]
        h_half = [evaluate_mle(col, half_pt, field=field, interpret=interpret) for col in h_cols]
        transcript.absorb_ints(f"{label_prefix}_h_sc", h_sc)
        transcript.absorb_ints(f"{label_prefix}_h_half", h_half)
    else:
        rho4 = transcript.squeeze_challenges_fp4(num_vars, label=f"{label_prefix}_rho")
        eq_rho4 = build_eq_table_fp4(rho4, ext_field=ext_field)
        sc_proof = prove_sumcheck_triple_fp4(
            eq_rho4, h_array, denom_array, transcript=transcript, ext_field=ext_field, interpret=interpret
        )
        sc_pt = sc_proof.challenges  # list[FP4]
        val_evals = val_eval_fn(sc_pt)
        transcript.absorb_fp4(f"{label_prefix}_vals", val_evals)
        half_pt4 = [ext_field.scalar_embed(inv_2) for _ in range(num_vars)]
        h_sc = [evaluate_mle_scalar_fp4(col, sc_pt, ext_field) for col in h_cols]  # type: ignore[arg-type]
        h_half = [evaluate_mle_scalar_fp4(col, half_pt4, ext_field) for col in h_cols]
        transcript.absorb_fp4(f"{label_prefix}_h_sc", h_sc)
        transcript.absorb_fp4(f"{label_prefix}_h_half", h_half)

    return DeferredLogUpProof(
        kind=kind,
        padded_size=padded_size,
        nonzero_multiplicities=nonzero_mults,
        witness_sum=witness_sum,
        reciprocal_sumcheck=sc_proof,
        sc_point=sc_pt,
        val_evals_at_sc=val_evals,
        h_col_evals_at_sc=h_sc,
        h_col_evals_at_half=h_half,
        low=low,
        high=high,
    )


def verify_deferred_logup_sumcheck(
    proof: DeferredLogUpProof,
    beta: int | FP4,
    gamma_or_safe: int | FP4,
    quant_config: QuantConfig,
    transcript: FiatShamirTranscript,
    ext_field: QuarticExtensionField | None = None,
    label_prefix: str = "dlogup",
) -> tuple[bool, list[tuple[list[int | FP4], int | FP4]]]:
    """Verify deferred LogUp Sumcheck & algebraic identities; return PCS claims `(pt, eval)`."""
    field = quant_config.field
    p = field.modulus
    num_vars = proof.padded_size.bit_length() - 1
    inv_2 = pow(2, p - 2, p)

    if proof.kind == "__range__":
        ok_t, table_sum, safe_gamma = verify_sparse_range_table_sum(
            proof.nonzero_multiplicities,
            proof.low,
            proof.high,
            proof.padded_size,
            gamma_or_safe,
            field,
            ext_field=ext_field,
        )
        expected_vals = 1
    else:
        ok_t, table_sum, safe_gamma = verify_sparse_act_table_sum(
            proof.nonzero_multiplicities,
            proof.padded_size,
            proof.kind,
            quant_config,
            beta,
            gamma_or_safe,
            ext_field=ext_field,
        )
        expected_vals = 2

    if not ok_t or len(proof.val_evals_at_sc) != expected_vals:
        return False, []

    expected_cols = 1 if ext_field is None else 4
    if len(proof.h_col_evals_at_sc) != expected_cols or len(proof.h_col_evals_at_half) != expected_cols:
        return False, []

    if ext_field is None:
        if (int(proof.witness_sum) % p) != int(table_sum):
            return False, []
        rho = transcript.squeeze_challenges(num_vars, label=f"{label_prefix}_rho")
        if (int(proof.reciprocal_sumcheck.claimed_sum) % p) != 1:
            return False, []
        ok_sc, chals = verify_sumcheck_triple(
            proof.reciprocal_sumcheck, num_vars=num_vars, transcript=transcript, field=field
        )
        if not ok_sc or chals != proof.sc_point:
            return False, []
        eq_val = _eq_eval_scalar(rho, chals, field, None)
        if (int(proof.reciprocal_sumcheck.final_e) % p) != int(eq_val):
            return False, []

        v_norm = [int(v) % p for v in proof.val_evals_at_sc]  # type: ignore[arg-type]
        transcript.absorb_ints(f"{label_prefix}_vals", v_norm)
        if proof.kind == "__range__":
            exp_denom = (int(safe_gamma) - v_norm[0]) % p
        else:
            exp_denom = (int(safe_gamma) - (v_norm[0] + int(beta) * v_norm[1])) % p  # type: ignore[arg-type]
        if (int(proof.reciprocal_sumcheck.final_b) % p) != exp_denom:
            return False, []

        hsc = [int(proof.h_col_evals_at_sc[0]) % p]
        hhalf = [int(proof.h_col_evals_at_half[0]) % p]
        transcript.absorb_ints(f"{label_prefix}_h_sc", hsc)
        transcript.absorb_ints(f"{label_prefix}_h_half", hhalf)
        if hsc[0] != (int(proof.reciprocal_sumcheck.final_a) % p):
            return False, []
        if (hhalf[0] * proof.padded_size) % p != (int(proof.witness_sum) % p):
            return False, []
        half_pt: list[int | FP4] = [inv_2] * num_vars
        return True, [(proof.sc_point, hsc[0]), (half_pt, hhalf[0])]

    w4 = (
        int(proof.witness_sum[0]) % p,  # type: ignore[index]
        int(proof.witness_sum[1]) % p,  # type: ignore[index]
        int(proof.witness_sum[2]) % p,  # type: ignore[index]
        int(proof.witness_sum[3]) % p,  # type: ignore[index]
    )
    if w4 != table_sum:
        return False, []
    rho4 = transcript.squeeze_challenges_fp4(num_vars, label=f"{label_prefix}_rho")
    cs4 = tuple(int(x) % p for x in proof.reciprocal_sumcheck.claimed_sum)  # type: ignore[union-attr]
    if cs4 != (1, 0, 0, 0):
        return False, []
    ok_sc, chals4 = verify_sumcheck_triple_fp4(
        proof.reciprocal_sumcheck, num_vars=num_vars, transcript=transcript, ext_field=ext_field
    )
    if not ok_sc or chals4 != [tuple(int(x) % p for x in c) for c in proof.sc_point]:  # type: ignore[union-attr]
        return False, []
    eq4 = _eq_eval_scalar(rho4, chals4, field, ext_field)
    fe4 = tuple(int(x) % p for x in proof.reciprocal_sumcheck.final_e)  # type: ignore[union-attr]
    if fe4 != eq4:
        return False, []

    v4_norm: list[FP4] = [
        (int(v[0]) % p, int(v[1]) % p, int(v[2]) % p, int(v[3]) % p)  # type: ignore[index]
        for v in proof.val_evals_at_sc
    ]
    transcript.absorb_fp4(f"{label_prefix}_vals", v4_norm)
    sg4: FP4 = safe_gamma  # type: ignore[assignment]
    if proof.kind == "__range__":
        exp_denom4 = ext_field.scalar_sub(sg4, v4_norm[0])
    else:
        b4: FP4 = beta  # type: ignore[assignment]
        w_val = ext_field.scalar_add(v4_norm[0], ext_field.scalar_mul(b4, v4_norm[1]))
        exp_denom4 = ext_field.scalar_sub(sg4, w_val)
    fb4 = tuple(int(x) % p for x in proof.reciprocal_sumcheck.final_b)  # type: ignore[union-attr]
    if fb4 != exp_denom4:
        return False, []

    hsc4: list[FP4] = [
        (int(c[0]) % p, int(c[1]) % p, int(c[2]) % p, int(c[3]) % p)  # type: ignore[index]
        for c in proof.h_col_evals_at_sc
    ]
    hhalf4: list[FP4] = [
        (int(c[0]) % p, int(c[1]) % p, int(c[2]) % p, int(c[3]) % p)  # type: ignore[index]
        for c in proof.h_col_evals_at_half
    ]
    transcript.absorb_fp4(f"{label_prefix}_h_sc", hsc4)
    transcript.absorb_fp4(f"{label_prefix}_h_half", hhalf4)

    recon_sc: FP4 = (0, 0, 0, 0)
    recon_half: FP4 = (0, 0, 0, 0)
    for c in range(4):
        basis = ext_field.embed_base_scalar_basis(c)
        recon_sc = ext_field.scalar_add(recon_sc, ext_field.scalar_mul(hsc4[c], basis))
        recon_half = ext_field.scalar_add(recon_half, ext_field.scalar_mul(hhalf4[c], basis))
    fa4 = tuple(int(x) % p for x in proof.reciprocal_sumcheck.final_a)  # type: ignore[union-attr]
    if recon_sc != fa4:
        return False, []
    if ext_field.scalar_mul_base(recon_half, proof.padded_size) != w4:
        return False, []

    half_pt4: list[int | FP4] = [ext_field.scalar_embed(inv_2) for _ in range(num_vars)]
    out_claims: list[tuple[list[int | FP4], int | FP4]] = []
    for c in range(4):
        out_claims.append((chals4, hsc4[c]))  # type: ignore[arg-type]
    for c in range(4):
        out_claims.append((half_pt4, hhalf4[c]))
    return True, out_claims
