"""Formal cryptographic soundness accounting and exact binary proof sizing."""

from __future__ import annotations

from dataclasses import dataclass
import math

from zkjax.pcs.fri import (
    BatchedMultilinearOpeningProof,
    MultilinearOpeningProof,
)
from zkjax.proofs.gkr import GKRCircuitProof, ZKCircuit
from zkjax.serialization import serialize_gkr_proof


@dataclass(frozen=True)
class SoundnessAnalysis:
    """Formal soundness error and proof-complexity breakdown for a `GKRCircuitProof`."""

    num_gates: int
    num_committed_wires: int
    num_pcs_openings: int
    total_sumcheck_rounds: int
    algebraic_bits_fp: float
    algebraic_bits_fp2: float
    algebraic_bits_fp4: float
    pcs_query_bits_johnson: float
    pcs_query_bits_rate: float
    proof_size_bytes: int
    challenge_field: str = "fp4"
    active_algebraic_bits: float = 0.0
    num_eval_claims: int = 0
    num_batched_pcs_openings: int = 0
    zk_blinding_enabled: bool = False


def estimate_proof_size_bytes(proof: GKRCircuitProof, modulus: int = 2013265921) -> int:
    """Exact binary serialized wire size in bytes for a `GKRCircuitProof`."""
    return len(serialize_gkr_proof(proof, modulus=modulus))


def analyze_circuit_soundness(
    circuit: ZKCircuit,
    proof: GKRCircuitProof,
    num_queries: int = 4,
    blowup_factor: int = 4,
) -> SoundnessAnalysis:
    """Compute Schwartz-Zippel algebraic soundness and BaseFold query soundness."""
    p = float(circuit.quant_config.field.modulus)
    table_size = 1 << circuit.quant_config.table_bits
    scale = circuit.quant_config.scale

    alg_numerator = 0.0
    total_sc_rounds = 0
    num_openings = 0
    num_eval_claims = 0

    def add_opening_terms(op: MultilinearOpeningProof) -> None:
        nonlocal alg_numerator, num_openings, num_eval_claims, total_sc_rounds
        num_openings += 1
        num_eval_claims += 1
        k_r = len(op.sumcheck_round_evals)
        total_sc_rounds += k_r
        dom = float(op.degree_bound * op.blowup_factor)
        alg_numerator += dom + 2.0 * k_r

    def add_batched_terms(bp: BatchedMultilinearOpeningProof) -> None:
        nonlocal alg_numerator, num_openings, num_eval_claims, total_sc_rounds
        num_openings += 1
        u_cnt = len(bp.claim_evals_at_z)
        num_eval_claims += u_cnt
        b_rounds = len(bp.batch_sumcheck_round_evals)
        bf_rounds = len(bp.basefold_sumcheck_round_evals)
        total_sc_rounds += b_rounds + bf_rounds
        alg_numerator += float(u_cnt) + 2.0 * (b_rounds + bf_rounds) + float(bp.domain_size)

    for gp in proof.gate_proofs:
        if gp.matmul_proof is not None:
            k_rounds = len(gp.matmul_proof.sumcheck_proof.round_evals)
            total_sc_rounds += k_rounds
            alg_numerator += 2.0 * k_rounds
        if gp.hadamard_proof is not None:
            h_rounds = len(gp.hadamard_proof.round_evals)
            total_sc_rounds += h_rounds
            alg_numerator += 3.0 * h_rounds
        if gp.activation_proof is not None:
            ap = gp.activation_proof
            r_rounds = len(ap.reciprocal_sumcheck.round_evals)
            total_sc_rounds += r_rounds
            alg_numerator += 1.0 + float(ap.padded_size + table_size) + 4.0 * r_rounds
            add_opening_terms(ap.h_opening_at_sc)
            add_opening_terms(ap.h_opening_at_half)
        if gp.rem_range_proof is not None:
            rp = gp.rem_range_proof
            r_rounds = len(rp.reciprocal_sumcheck.round_evals)
            total_sc_rounds += r_rounds
            alg_numerator += float(rp.padded_size + scale) + 4.0 * r_rounds
            add_opening_terms(rp.h_opening_at_sc)
            add_opening_terms(rp.h_opening_at_half)
        if gp.y_range_proof is not None:
            yp = gp.y_range_proof
            r_rounds = len(yp.reciprocal_sumcheck.round_evals)
            total_sc_rounds += r_rounds
            alg_numerator += float(yp.padded_size + table_size) + 4.0 * r_rounds
            add_opening_terms(yp.h_opening_at_sc)
            add_opening_terms(yp.h_opening_at_half)

        for op in gp.claim_openings:
            add_opening_terms(op)
        for op in gp.wire_openings.values():
            add_opening_terms(op)

    for op_list in proof.leaf_wire_openings.values():
        for op in op_list:
            add_opening_terms(op)

    # Deferred LogUp proofs + Batched BaseFold openings
    for dlp in proof.deferred_logup_proofs.values():
        r_rounds = len(dlp.reciprocal_sumcheck.round_evals)
        total_sc_rounds += r_rounds
        if dlp.kind == "__range__":
            t_len = float(dlp.high - dlp.low + 1)
            alg_numerator += float(dlp.padded_size) + t_len + 4.0 * r_rounds
        else:
            alg_numerator += 1.0 + float(dlp.padded_size + table_size) + 4.0 * r_rounds

    for bp in proof.batched_openings.values():
        add_batched_terms(bp)

    alg_numerator = max(alg_numerator, 1.0)
    bits_fp = max(0.0, -math.log2(min(1.0, alg_numerator / p)))
    bits_fp2 = max(0.0, -math.log2(min(1.0, alg_numerator / (p**2))))
    bits_fp4 = max(0.0, -math.log2(min(1.0, alg_numerator / (p**4))))

    active_bits = bits_fp4 if proof.challenge_field == "fp4" else bits_fp
    pcs_bits_johnson = float(num_queries) * 0.5 * math.log2(float(blowup_factor))
    pcs_bits_rate = float(num_queries) * math.log2(float(blowup_factor))

    committed_count = (
        len(proof.wire_commitments)
        + sum(c.num_polys for c in proof.phase1_packed_commitments.values())
    )
    size_bytes = estimate_proof_size_bytes(
        proof, modulus=circuit.quant_config.field.modulus
    )

    return SoundnessAnalysis(
        num_gates=len(circuit.gates),
        num_committed_wires=committed_count,
        num_pcs_openings=num_openings,
        total_sumcheck_rounds=total_sc_rounds,
        algebraic_bits_fp=round(bits_fp, 2),
        algebraic_bits_fp2=round(bits_fp2, 2),
        algebraic_bits_fp4=round(bits_fp4, 2),
        pcs_query_bits_johnson=round(pcs_bits_johnson, 2),
        pcs_query_bits_rate=round(pcs_bits_rate, 2),
        proof_size_bytes=size_bytes,
        challenge_field=proof.challenge_field,
        active_algebraic_bits=round(active_bits, 2),
        num_eval_claims=num_eval_claims,
        num_batched_pcs_openings=len(proof.batched_openings),
        zk_blinding_enabled=proof.zk_blinding,
    )
