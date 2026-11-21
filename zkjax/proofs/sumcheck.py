"""Sumcheck protocol prover and verifier powered by Pallas kernels (F_p & F_{p^4})."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import jax
import jax.numpy as jnp

from zkjax.fiat_shamir import FiatShamirTranscript
from zkjax.field import DEFAULT_FIELD, FP4, PrimeField, QuarticExtensionField
from zkjax.pallas_kernels.common import next_power_of_two
from zkjax.pallas_kernels.field_kernels import pallas_matmul_mod
from zkjax.pallas_kernels.sumcheck_kernels import (
    build_eq_table,
    build_eq_table_fp4,
    pallas_mle_fold,
    pallas_mle_fold_fp4,
    pallas_sumcheck_deg2_round,
    pallas_sumcheck_deg2_round_fp4,
    pallas_sumcheck_deg3_round,
    pallas_sumcheck_deg3_round_fp4,
)


@dataclass(frozen=True)
class SumcheckProductProof:
    """Non-interactive proof for `sum_{x in {0,1}^k} A(x) * B(x) = claimed_sum`."""

    claimed_sum: int | FP4
    round_evals: list[tuple[int | FP4, int | FP4, int | FP4]]
    challenges: list[int | FP4]
    final_a: int | FP4
    final_b: int | FP4
    challenge_field: str = "fp"


@dataclass(frozen=True)
class SumcheckTripleProof:
    """Non-interactive proof for `sum_{x in {0,1}^k} E(x) * A(x) * B(x) = claimed_sum`."""

    claimed_sum: int | FP4
    round_evals: list[tuple[int | FP4, int | FP4, int | FP4, int | FP4]]
    challenges: list[int | FP4]
    final_e: int | FP4
    final_a: int | FP4
    final_b: int | FP4
    challenge_field: str = "fp"


def _row_to_fp4(arr: jax.Array, modulus: int) -> FP4:
    return (
        int(arr[0]) % modulus,
        int(arr[1]) % modulus,
        int(arr[2]) % modulus,
        int(arr[3]) % modulus,
    )


def _norm_fp4(val: int | FP4, modulus: int) -> FP4:
    if isinstance(val, (tuple, list)):
        return (
            int(val[0]) % modulus,
            int(val[1]) % modulus,
            int(val[2]) % modulus,
            int(val[3]) % modulus,
        )
    return (int(val) % modulus, 0, 0, 0)


def _to_fp4_table(table: jax.Array, ext_field: QuarticExtensionField) -> jax.Array:
    arr = jnp.asarray(table, dtype=jnp.int64)
    if arr.ndim == 2 and arr.shape[-1] == 4:
        return ext_field.base.to_field(arr)
    return ext_field.embed_base(ext_field.base.to_field(arr).reshape(-1))


def prove_sumcheck_product(
    a_table: jax.Array,
    b_table: jax.Array,
    transcript: FiatShamirTranscript,
    field: PrimeField = DEFAULT_FIELD,
    interpret: bool | None = None,
) -> SumcheckProductProof:
    """Prove `sum_{x in {0,1}^k} A(x) * B(x) = S` over F_p using Pallas kernels."""
    a = field.to_field(a_table).reshape(-1)
    b = field.to_field(b_table).reshape(-1)
    n = a.shape[0]
    if n < 2 or (n & (n - 1)) != 0 or b.shape[0] != n:
        raise ValueError(
            f"Tables must have matching power-of-2 length >= 2, got {a.shape}, {b.shape}"
        )

    num_vars = n.bit_length() - 1
    claimed_sum = int(jnp.mod(jnp.sum(field.mul(a, b)), field.modulus))
    transcript.absorb_ints("sumcheck_deg2_claimed_sum", [claimed_sum])

    round_evals: list[tuple[int | FP4, int | FP4, int | FP4]] = []
    challenges: list[int | FP4] = []
    cur_a, cur_b = a, b

    for r_idx in range(num_vars):
        evals = pallas_sumcheck_deg2_round(
            cur_a, cur_b, field=field, interpret=interpret
        )
        s0, s1, s2 = int(evals[0]), int(evals[1]), int(evals[2])
        round_evals.append((s0, s1, s2))
        transcript.absorb_ints(f"sumcheck_deg2_round_{r_idx}", [s0, s1, s2])

        chal = transcript.squeeze_challenge(f"sumcheck_deg2_chal_{r_idx}")
        challenges.append(chal)

        cur_a = pallas_mle_fold(cur_a, chal, field=field, interpret=interpret)
        cur_b = pallas_mle_fold(cur_b, chal, field=field, interpret=interpret)

    final_a = int(cur_a[0]) % field.modulus
    final_b = int(cur_b[0]) % field.modulus
    transcript.absorb_ints("sumcheck_deg2_finals", [final_a, final_b])

    return SumcheckProductProof(
        claimed_sum=claimed_sum,
        round_evals=round_evals,
        challenges=challenges,
        final_a=final_a,
        final_b=final_b,
        challenge_field="fp",
    )


def verify_sumcheck_product(
    proof: SumcheckProductProof,
    num_vars: int,
    transcript: FiatShamirTranscript,
    field: PrimeField = DEFAULT_FIELD,
) -> tuple[bool, list[int]]:
    """Verify a base-field degree-2 Sumcheck proof and return `(is_valid, challenges)`."""
    if proof.challenge_field != "fp" or len(proof.round_evals) != num_vars:
        return False, []

    p = field.modulus
    claimed = int(proof.claimed_sum) % p  # type: ignore[arg-type]
    transcript.absorb_ints("sumcheck_deg2_claimed_sum", [claimed])
    expected_sum = claimed
    challenges: list[int] = []

    for r_idx, rnd in enumerate(proof.round_evals):
        s0, s1, s2 = int(rnd[0]) % p, int(rnd[1]) % p, int(rnd[2]) % p  # type: ignore[arg-type]
        if (s0 + s1) % p != expected_sum:
            return False, []
        transcript.absorb_ints(f"sumcheck_deg2_round_{r_idx}", [s0, s1, s2])
        chal = transcript.squeeze_challenge(f"sumcheck_deg2_chal_{r_idx}")
        challenges.append(chal)
        expected_sum = field.interpolate_and_eval_small([0, 1, 2], [s0, s1, s2], chal)

    fa = int(proof.final_a) % p  # type: ignore[arg-type]
    fb = int(proof.final_b) % p  # type: ignore[arg-type]
    transcript.absorb_ints("sumcheck_deg2_finals", [fa, fb])
    if challenges != [int(c) % p for c in proof.challenges]:  # type: ignore[arg-type]
        return False, []
    if (fa * fb) % p != expected_sum:
        return False, []

    return True, challenges


def prove_sumcheck_product_fp4(
    a_table: jax.Array,
    b_table: jax.Array,
    transcript: FiatShamirTranscript,
    ext_field: QuarticExtensionField,
    interpret: bool | None = None,
) -> SumcheckProductProof:
    """Prove `sum_{x in {0,1}^k} A(x) * B(x) = S` over F_{p^4} via Pallas kernels."""
    p = ext_field.base.modulus
    a = _to_fp4_table(a_table, ext_field)
    b = _to_fp4_table(b_table, ext_field)
    n = a.shape[0]
    if n < 2 or (n & (n - 1)) != 0 or b.shape[0] != n:
        raise ValueError(
            f"Tables must have matching power-of-2 length >= 2, got {a.shape}, {b.shape}"
        )

    num_vars = n.bit_length() - 1
    claimed_vec = jnp.mod(jnp.sum(ext_field.mul(a, b), axis=0), p)
    claimed_sum = _row_to_fp4(claimed_vec, p)
    transcript.absorb_fp4("sumcheck_deg2_claimed_sum", [claimed_sum])

    round_evals: list[tuple[int | FP4, int | FP4, int | FP4]] = []
    challenges: list[int | FP4] = []
    cur_a, cur_b = a, b

    for r_idx in range(num_vars):
        evals = pallas_sumcheck_deg2_round_fp4(
            cur_a, cur_b, ext_field=ext_field, interpret=interpret
        )
        s0 = _row_to_fp4(evals[0], p)
        s1 = _row_to_fp4(evals[1], p)
        s2 = _row_to_fp4(evals[2], p)
        round_evals.append((s0, s1, s2))
        transcript.absorb_fp4(f"sumcheck_deg2_round_{r_idx}", [s0, s1, s2])

        chal = transcript.squeeze_challenge_fp4(f"sumcheck_deg2_chal_{r_idx}")
        challenges.append(chal)

        cur_a = pallas_mle_fold_fp4(cur_a, chal, ext_field=ext_field, interpret=interpret)
        cur_b = pallas_mle_fold_fp4(cur_b, chal, ext_field=ext_field, interpret=interpret)

    final_a = _row_to_fp4(cur_a[0], p)
    final_b = _row_to_fp4(cur_b[0], p)
    transcript.absorb_fp4("sumcheck_deg2_finals", [final_a, final_b])

    return SumcheckProductProof(
        claimed_sum=claimed_sum,
        round_evals=round_evals,
        challenges=challenges,
        final_a=final_a,
        final_b=final_b,
        challenge_field="fp4",
    )


def verify_sumcheck_product_fp4(
    proof: SumcheckProductProof,
    num_vars: int,
    transcript: FiatShamirTranscript,
    ext_field: QuarticExtensionField,
) -> tuple[bool, list[FP4]]:
    """Verify an F_{p^4} degree-2 Sumcheck proof and return `(is_valid, challenges)`."""
    if proof.challenge_field != "fp4" or len(proof.round_evals) != num_vars:
        return False, []

    p = ext_field.base.modulus
    claimed = _norm_fp4(proof.claimed_sum, p)
    transcript.absorb_fp4("sumcheck_deg2_claimed_sum", [claimed])
    expected = claimed
    challenges: list[FP4] = []

    for r_idx, rnd in enumerate(proof.round_evals):
        s0 = _norm_fp4(rnd[0], p)
        s1 = _norm_fp4(rnd[1], p)
        s2 = _norm_fp4(rnd[2], p)
        if ext_field.scalar_add(s0, s1) != expected:
            return False, []
        transcript.absorb_fp4(f"sumcheck_deg2_round_{r_idx}", [s0, s1, s2])
        chal = transcript.squeeze_challenge_fp4(f"sumcheck_deg2_chal_{r_idx}")
        challenges.append(chal)
        expected = ext_field.scalar_interpolate_and_eval([0, 1, 2], [s0, s1, s2], chal)

    fa = _norm_fp4(proof.final_a, p)
    fb = _norm_fp4(proof.final_b, p)
    transcript.absorb_fp4("sumcheck_deg2_finals", [fa, fb])
    if challenges != [_norm_fp4(c, p) for c in proof.challenges]:
        return False, []
    if ext_field.scalar_mul(fa, fb) != expected:
        return False, []

    return True, challenges


def prove_sumcheck_triple(
    e_table: jax.Array,
    a_table: jax.Array,
    b_table: jax.Array,
    transcript: FiatShamirTranscript,
    field: PrimeField = DEFAULT_FIELD,
    interpret: bool | None = None,
) -> SumcheckTripleProof:
    """Prove `sum_{x in {0,1}^k} E(x) * A(x) * B(x) = S` via Pallas deg-3 kernels."""
    e = field.to_field(e_table).reshape(-1)
    a = field.to_field(a_table).reshape(-1)
    b = field.to_field(b_table).reshape(-1)
    n = e.shape[0]
    num_vars = n.bit_length() - 1

    claimed_sum = int(jnp.mod(jnp.sum(field.mul(e, field.mul(a, b))), field.modulus))
    transcript.absorb_ints("sumcheck_deg3_claimed_sum", [claimed_sum])

    round_evals: list[tuple[int | FP4, int | FP4, int | FP4, int | FP4]] = []
    challenges: list[int | FP4] = []
    cur_e, cur_a, cur_b = e, a, b

    for r_idx in range(num_vars):
        evals = pallas_sumcheck_deg3_round(
            cur_e, cur_a, cur_b, field=field, interpret=interpret
        )
        s0, s1, s2, s3 = int(evals[0]), int(evals[1]), int(evals[2]), int(evals[3])
        round_evals.append((s0, s1, s2, s3))
        transcript.absorb_ints(f"sumcheck_deg3_round_{r_idx}", [s0, s1, s2, s3])

        chal = transcript.squeeze_challenge(f"sumcheck_deg3_chal_{r_idx}")
        challenges.append(chal)

        cur_e = pallas_mle_fold(cur_e, chal, field=field, interpret=interpret)
        cur_a = pallas_mle_fold(cur_a, chal, field=field, interpret=interpret)
        cur_b = pallas_mle_fold(cur_b, chal, field=field, interpret=interpret)

    final_e = int(cur_e[0]) % field.modulus
    final_a = int(cur_a[0]) % field.modulus
    final_b = int(cur_b[0]) % field.modulus
    transcript.absorb_ints("sumcheck_deg3_finals", [final_e, final_a, final_b])

    return SumcheckTripleProof(
        claimed_sum=claimed_sum,
        round_evals=round_evals,
        challenges=challenges,
        final_e=final_e,
        final_a=final_a,
        final_b=final_b,
        challenge_field="fp",
    )


def verify_sumcheck_triple(
    proof: SumcheckTripleProof,
    num_vars: int,
    transcript: FiatShamirTranscript,
    field: PrimeField = DEFAULT_FIELD,
) -> tuple[bool, list[int]]:
    """Verify a base-field degree-3 Sumcheck proof and return `(is_valid, challenges)`."""
    if proof.challenge_field != "fp" or len(proof.round_evals) != num_vars:
        return False, []

    p = field.modulus
    claimed = int(proof.claimed_sum) % p  # type: ignore[arg-type]
    transcript.absorb_ints("sumcheck_deg3_claimed_sum", [claimed])
    expected_sum = claimed
    challenges: list[int] = []

    for r_idx, rnd in enumerate(proof.round_evals):
        s0, s1, s2, s3 = (
            int(rnd[0]) % p,  # type: ignore[arg-type]
            int(rnd[1]) % p,  # type: ignore[arg-type]
            int(rnd[2]) % p,  # type: ignore[arg-type]
            int(rnd[3]) % p,  # type: ignore[arg-type]
        )
        if (s0 + s1) % p != expected_sum:
            return False, []
        transcript.absorb_ints(f"sumcheck_deg3_round_{r_idx}", [s0, s1, s2, s3])
        chal = transcript.squeeze_challenge(f"sumcheck_deg3_chal_{r_idx}")
        challenges.append(chal)
        expected_sum = field.interpolate_and_eval_small([0, 1, 2, 3], [s0, s1, s2, s3], chal)

    fe = int(proof.final_e) % p  # type: ignore[arg-type]
    fa = int(proof.final_a) % p  # type: ignore[arg-type]
    fb = int(proof.final_b) % p  # type: ignore[arg-type]
    transcript.absorb_ints("sumcheck_deg3_finals", [fe, fa, fb])
    if challenges != [int(c) % p for c in proof.challenges]:  # type: ignore[arg-type]
        return False, []
    prod = (((fe * fa) % p) * fb) % p
    if prod != expected_sum:
        return False, []

    return True, challenges


def prove_sumcheck_triple_fp4(
    e_table: jax.Array,
    a_table: jax.Array,
    b_table: jax.Array,
    transcript: FiatShamirTranscript,
    ext_field: QuarticExtensionField,
    interpret: bool | None = None,
) -> SumcheckTripleProof:
    """Prove `sum_{x in {0,1}^k} E(x) * A(x) * B(x) = S` over F_{p^4} via Pallas kernels."""
    p = ext_field.base.modulus
    e = _to_fp4_table(e_table, ext_field)
    a = _to_fp4_table(a_table, ext_field)
    b = _to_fp4_table(b_table, ext_field)
    n = e.shape[0]
    num_vars = n.bit_length() - 1

    claimed_vec = jnp.mod(jnp.sum(ext_field.mul(e, ext_field.mul(a, b)), axis=0), p)
    claimed_sum = _row_to_fp4(claimed_vec, p)
    transcript.absorb_fp4("sumcheck_deg3_claimed_sum", [claimed_sum])

    round_evals: list[tuple[int | FP4, int | FP4, int | FP4, int | FP4]] = []
    challenges: list[int | FP4] = []
    cur_e, cur_a, cur_b = e, a, b

    for r_idx in range(num_vars):
        evals = pallas_sumcheck_deg3_round_fp4(
            cur_e, cur_a, cur_b, ext_field=ext_field, interpret=interpret
        )
        s0 = _row_to_fp4(evals[0], p)
        s1 = _row_to_fp4(evals[1], p)
        s2 = _row_to_fp4(evals[2], p)
        s3 = _row_to_fp4(evals[3], p)
        round_evals.append((s0, s1, s2, s3))
        transcript.absorb_fp4(f"sumcheck_deg3_round_{r_idx}", [s0, s1, s2, s3])

        chal = transcript.squeeze_challenge_fp4(f"sumcheck_deg3_chal_{r_idx}")
        challenges.append(chal)

        cur_e = pallas_mle_fold_fp4(cur_e, chal, ext_field=ext_field, interpret=interpret)
        cur_a = pallas_mle_fold_fp4(cur_a, chal, ext_field=ext_field, interpret=interpret)
        cur_b = pallas_mle_fold_fp4(cur_b, chal, ext_field=ext_field, interpret=interpret)

    final_e = _row_to_fp4(cur_e[0], p)
    final_a = _row_to_fp4(cur_a[0], p)
    final_b = _row_to_fp4(cur_b[0], p)
    transcript.absorb_fp4("sumcheck_deg3_finals", [final_e, final_a, final_b])

    return SumcheckTripleProof(
        claimed_sum=claimed_sum,
        round_evals=round_evals,
        challenges=challenges,
        final_e=final_e,
        final_a=final_a,
        final_b=final_b,
        challenge_field="fp4",
    )


def verify_sumcheck_triple_fp4(
    proof: SumcheckTripleProof,
    num_vars: int,
    transcript: FiatShamirTranscript,
    ext_field: QuarticExtensionField,
) -> tuple[bool, list[FP4]]:
    """Verify an F_{p^4} degree-3 Sumcheck proof and return `(is_valid, challenges)`."""
    if proof.challenge_field != "fp4" or len(proof.round_evals) != num_vars:
        return False, []

    p = ext_field.base.modulus
    claimed = _norm_fp4(proof.claimed_sum, p)
    transcript.absorb_fp4("sumcheck_deg3_claimed_sum", [claimed])
    expected = claimed
    challenges: list[FP4] = []

    for r_idx, rnd in enumerate(proof.round_evals):
        s0 = _norm_fp4(rnd[0], p)
        s1 = _norm_fp4(rnd[1], p)
        s2 = _norm_fp4(rnd[2], p)
        s3 = _norm_fp4(rnd[3], p)
        if ext_field.scalar_add(s0, s1) != expected:
            return False, []
        transcript.absorb_fp4(f"sumcheck_deg3_round_{r_idx}", [s0, s1, s2, s3])
        chal = transcript.squeeze_challenge_fp4(f"sumcheck_deg3_chal_{r_idx}")
        challenges.append(chal)
        expected = ext_field.scalar_interpolate_and_eval(
            [0, 1, 2, 3], [s0, s1, s2, s3], chal
        )

    fe = _norm_fp4(proof.final_e, p)
    fa = _norm_fp4(proof.final_a, p)
    fb = _norm_fp4(proof.final_b, p)
    transcript.absorb_fp4("sumcheck_deg3_finals", [fe, fa, fb])
    if challenges != [_norm_fp4(c, p) for c in proof.challenges]:
        return False, []
    prod = ext_field.scalar_mul(ext_field.scalar_mul(fe, fa), fb)
    if prod != expected:
        return False, []

    return True, challenges


@dataclass(frozen=True)
class MatMulSumcheckProof:
    """Thaler GKR MatMul Sumcheck proof reducing ~C(r_i, r_j) to ~A(r_i, r_k) * ~B(k, r_j)."""

    r_i: list[int | FP4]
    r_j: list[int | FP4]
    r_k: list[int | FP4]
    claimed_c_eval: int | FP4
    sumcheck_proof: SumcheckProductProof
    a_eval: int | FP4
    b_eval: int | FP4
    padded_shapes: tuple[int, int, int]  # (M_pad, K_pad, N_pad)


def pad_matmul_operands(
    a: jax.Array,
    b: jax.Array,
    field: PrimeField = DEFAULT_FIELD,
) -> tuple[jax.Array, jax.Array, tuple[int, int, int]]:
    """Pad 2D matrices `A (M, K)` and `B (K, N)` to power-of-2 dimensions `>= 2`."""
    a_2d = jnp.atleast_2d(field.to_field(a))
    b_2d = jnp.atleast_2d(field.to_field(b))
    m, k = a_2d.shape
    kb, n = b_2d.shape
    if k != kb:
        raise ValueError(f"Incompatible matmul shapes: {a_2d.shape} vs {b_2d.shape}")

    m_pad = max(2, next_power_of_two(m))
    k_pad = max(2, next_power_of_two(k))
    n_pad = max(2, next_power_of_two(n))

    a_pad = jnp.pad(a_2d, ((0, m_pad - m), (0, k_pad - k)))
    b_pad = jnp.pad(b_2d, ((0, k_pad - k), (0, n_pad - n)))
    return a_pad, b_pad, (m_pad, k_pad, n_pad)


def prove_matmul_sumcheck(
    a: jax.Array,
    b: jax.Array,
    r_i: Sequence[int],
    r_j: Sequence[int],
    transcript: FiatShamirTranscript,
    field: PrimeField = DEFAULT_FIELD,
    interpret: bool | None = None,
) -> MatMulSumcheckProof:
    """Prove `~C(r_i, r_j) = sum_k ~A(r_i, k) * ~B(k, r_j)` over F_p via Pallas."""
    a_pad, b_pad, (m_pad, k_pad, n_pad) = pad_matmul_operands(a, b, field=field)
    v_m = m_pad.bit_length() - 1
    v_n = n_pad.bit_length() - 1
    if len(r_i) != v_m or len(r_j) != v_n:
        raise ValueError(
            f"Expected r_i of len {v_m} and r_j of len {v_n}, got {len(r_i)}, {len(r_j)}"
        )

    f_a = a_pad.reshape(-1)
    for r in r_i:
        f_a = pallas_mle_fold(f_a, r, field=field, interpret=interpret)

    eq_rj = build_eq_table(list(r_j), field=field)
    f_b = pallas_matmul_mod(b_pad, eq_rj, field=field, interpret=interpret)

    sc_proof = prove_sumcheck_product(
        f_a, f_b, transcript=transcript, field=field, interpret=interpret
    )
    return MatMulSumcheckProof(
        r_i=[int(x) % field.modulus for x in r_i],
        r_j=[int(x) % field.modulus for x in r_j],
        r_k=sc_proof.challenges,
        claimed_c_eval=sc_proof.claimed_sum,
        sumcheck_proof=sc_proof,
        a_eval=sc_proof.final_a,
        b_eval=sc_proof.final_b,
        padded_shapes=(m_pad, k_pad, n_pad),
    )


def verify_matmul_sumcheck(
    proof: MatMulSumcheckProof,
    expected_c_eval: int,
    transcript: FiatShamirTranscript,
    field: PrimeField = DEFAULT_FIELD,
) -> tuple[bool, list[int], list[int]]:
    """Verify a base-field GKR MatMul Sumcheck proof."""
    if int(proof.claimed_c_eval) % field.modulus != expected_c_eval % field.modulus:  # type: ignore[arg-type]
        return False, [], []
    _, k_pad, _ = proof.padded_shapes
    v_k = k_pad.bit_length() - 1
    ok, chals = verify_sumcheck_product(
        proof.sumcheck_proof, num_vars=v_k, transcript=transcript, field=field
    )
    if not ok:
        return False, [], []
    point_a = [int(x) for x in proof.r_i] + chals
    point_b = chals + [int(x) for x in proof.r_j]
    return True, point_a, point_b


def prove_matmul_sumcheck_fp4(
    a: jax.Array,
    b: jax.Array,
    r_i: Sequence[FP4],
    r_j: Sequence[FP4],
    transcript: FiatShamirTranscript,
    ext_field: QuarticExtensionField,
    interpret: bool | None = None,
) -> MatMulSumcheckProof:
    """Prove `~C(r_i, r_j) = sum_k ~A(r_i, k) * ~B(k, r_j)` over F_{p^4} via Pallas."""
    base = ext_field.base
    p = base.modulus
    a_pad, b_pad, (m_pad, k_pad, n_pad) = pad_matmul_operands(a, b, field=base)
    v_m = m_pad.bit_length() - 1
    v_n = n_pad.bit_length() - 1
    if len(r_i) != v_m or len(r_j) != v_n:
        raise ValueError(
            f"Expected r_i of len {v_m} and r_j of len {v_n}, got {len(r_i)}, {len(r_j)}"
        )

    f_a = ext_field.embed_base(a_pad.reshape(-1))
    for r in r_i:
        f_a = pallas_mle_fold_fp4(f_a, r, ext_field=ext_field, interpret=interpret)

    # Fold B(k, j) along j = r_j in F_{p^4} using 4 cached Pallas base-field matmul lanes
    eq_rj4 = build_eq_table_fp4(r_j, ext_field=ext_field)  # (n_pad, 4)
    lanes = [
        pallas_matmul_mod(b_pad, eq_rj4[:, c], field=base, interpret=interpret)
        for c in range(4)
    ]
    f_b = jnp.stack(lanes, axis=-1)  # (k_pad, 4)

    sc_proof = prove_sumcheck_product_fp4(
        f_a, f_b, transcript=transcript, ext_field=ext_field, interpret=interpret
    )
    return MatMulSumcheckProof(
        r_i=[_norm_fp4(x, p) for x in r_i],
        r_j=[_norm_fp4(x, p) for x in r_j],
        r_k=sc_proof.challenges,
        claimed_c_eval=sc_proof.claimed_sum,
        sumcheck_proof=sc_proof,
        a_eval=sc_proof.final_a,
        b_eval=sc_proof.final_b,
        padded_shapes=(m_pad, k_pad, n_pad),
    )


def verify_matmul_sumcheck_fp4(
    proof: MatMulSumcheckProof,
    expected_c_eval: FP4,
    transcript: FiatShamirTranscript,
    ext_field: QuarticExtensionField,
) -> tuple[bool, list[FP4], list[FP4]]:
    """Verify an F_{p^4} GKR MatMul Sumcheck proof."""
    p = ext_field.base.modulus
    if _norm_fp4(proof.claimed_c_eval, p) != _norm_fp4(expected_c_eval, p):
        return False, [], []
    _, k_pad, _ = proof.padded_shapes
    v_k = k_pad.bit_length() - 1
    ok, chals = verify_sumcheck_product_fp4(
        proof.sumcheck_proof, num_vars=v_k, transcript=transcript, ext_field=ext_field
    )
    if not ok:
        return False, [], []
    r_i_n = [_norm_fp4(x, p) for x in proof.r_i]
    r_j_n = [_norm_fp4(x, p) for x in proof.r_j]
    return True, r_i_n + chals, chals + r_j_n
