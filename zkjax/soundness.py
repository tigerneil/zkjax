"""Formal cryptographic soundness accounting and exact binary proof sizing."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

from zkjax.pcs.fri import (
    BatchedMultilinearOpeningProof,
    MultilinearOpeningProof,
)
from zkjax.proofs.gkr import GKRCircuitProof, ZKCircuit
from zkjax.serialization import serialize_gkr_proof


@dataclass(frozen=True)
class SecurityProfile:
    """Named cryptographic security configuration for `zkjax` commitments & proofs."""

    name: str
    description: str
    challenge_field: str
    blowup_factor: int
    num_queries: int
    pow_bits: int
    zk_blinding: bool
    batched_pcs: bool
    target_bits_johnson: int
    target_bits_rate: int


SECURITY_PROFILES: dict[str, SecurityProfile] = {
    "fast": SecurityProfile(
        name="fast",
        description="Fast development & CI profile (4 queries, rate-4, 0-bit PoW, F_{p^4} + ZK).",
        challenge_field="fp4",
        blowup_factor=4,
        num_queries=4,
        pow_bits=0,
        zk_blinding=True,
        batched_pcs=True,
        target_bits_johnson=4,
        target_bits_rate=8,
    ),
    "standard_80": SecurityProfile(
        name="standard_80",
        description="80+-bit rate-bound BaseFold soundness (24 queries, rate-8, 16-bit PoW, F_{p^4} + ZK).",
        challenge_field="fp4",
        blowup_factor=8,
        num_queries=24,
        pow_bits=16,
        zk_blinding=True,
        batched_pcs=True,
        target_bits_johnson=52,
        target_bits_rate=88,
    ),
    "production_100": SecurityProfile(
        name="production_100",
        description="100+-bit rate-bound BaseFold soundness (28 queries, rate-8, 18-bit PoW, F_{p^4} + ZK).",
        challenge_field="fp4",
        blowup_factor=8,
        num_queries=28,
        pow_bits=18,
        zk_blinding=True,
        batched_pcs=True,
        target_bits_johnson=60,
        target_bits_rate=102,
    ),
    "production_128": SecurityProfile(
        name="production_128",
        description="High-security 128+-bit rate-bound / 80-bit Johnson profile (30 queries, rate-16, 20-bit PoW).",
        challenge_field="fp4",
        blowup_factor=16,
        num_queries=30,
        pow_bits=20,
        zk_blinding=True,
        batched_pcs=True,
        target_bits_johnson=80,
        target_bits_rate=140,
    ),
}


def resolve_security_profile(profile: str | SecurityProfile) -> SecurityProfile:
    """Resolve a profile name or `SecurityProfile` instance."""
    if isinstance(profile, SecurityProfile):
        return profile
    if profile not in SECURITY_PROFILES:
        valid = ", ".join(sorted(SECURITY_PROFILES.keys()))
        raise ValueError(f"Unknown security profile {profile!r}. Choose from: {valid}")
    return SECURITY_PROFILES[profile]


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
    blowup_factor: int = 4
    pow_bits: int = 0
    total_soundness_bits_rate: float = 0.0
    total_soundness_bits_johnson: float = 0.0
    total_soundness_bits: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def summary(self) -> str:
        return (
            f"Soundness(field={self.challenge_field}, alg={self.active_algebraic_bits:.1f}b, "
            f"pcs_rate={self.pcs_query_bits_rate:.1f}b, pcs_johnson={self.pcs_query_bits_johnson:.1f}b, "
            f"blowup={self.blowup_factor}, pow={self.pow_bits}b, "
            f"total_rate={self.total_soundness_bits_rate:.1f}b, "
            f"total_johnson={self.total_soundness_bits_johnson:.1f}b, "
            f"size={self.proof_size_bytes}B)"
        )


def estimate_proof_size_bytes(proof: GKRCircuitProof, modulus: int = 2013265921) -> int:
    """Exact binary serialized wire size in bytes for a `GKRCircuitProof`."""
    return len(serialize_gkr_proof(proof, modulus=modulus))


def analyze_circuit_soundness(
    circuit: ZKCircuit,
    proof: GKRCircuitProof,
    num_queries: int = 4,
    blowup_factor: int | None = None,
    pow_bits: int | None = None,
) -> SoundnessAnalysis:
    """Compute Schwartz-Zippel algebraic soundness and BaseFold + PoW query soundness."""
    eff_blowup = int(getattr(proof, "blowup_factor", 4)) if blowup_factor is None else int(blowup_factor)
    eff_pow = int(getattr(proof, "pow_bits", 0)) if pow_bits is None else int(pow_bits)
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
    pcs_bits_johnson = float(num_queries) * 0.5 * math.log2(float(eff_blowup)) + float(eff_pow)
    pcs_bits_rate = float(num_queries) * math.log2(float(eff_blowup)) + float(eff_pow)
    total_rate = min(active_bits, pcs_bits_rate)
    total_johnson = min(active_bits, pcs_bits_johnson)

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
        blowup_factor=eff_blowup,
        pow_bits=eff_pow,
        total_soundness_bits_rate=round(total_rate, 2),
        total_soundness_bits_johnson=round(total_johnson, 2),
        total_soundness_bits=round(total_johnson, 2),
    )
