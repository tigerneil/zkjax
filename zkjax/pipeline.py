"""Streaming Zero-Knowledge Multi-Layer Model Chaining with Private Hidden Activations."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import secrets
import time
from typing import Any, Callable, Sequence
import jax
import numpy as np

from zkjax.pcs.fri import CommittedTensorState, MultilinearCommitment, _derive_child_seed
from zkjax.quantization import QuantConfig
from zkjax.soundness import SecurityProfile, resolve_security_profile
from zkjax.transparent_ai import (
    ModelCommitment,
    ProverModelState,
    VerificationReport,
    ZKReceipt,
    _prove_with_states,
    commit_model,
    verify,
)


def _compute_pipeline_root(
    stage_names: Sequence[str],
    stage_commitments: Sequence[ModelCommitment],
    quant_config: QuantConfig,
) -> str:
    """Deterministic cryptographic root binding ordered stage names and model commitments."""
    h = hashlib.blake2b(digest_size=32)
    h.update(b"zkjax-pipeline-commitment-v4|")
    h.update(
        f"{quant_config.field.name}:{quant_config.frac_bits}:{quant_config.table_bits}|".encode(
            "utf-8"
        )
    )
    for name, mc in zip(stage_names, stage_commitments):
        h.update(name.encode("utf-8"))
        h.update(b"|")
        h.update(mc.model_root.encode("ascii"))
        h.update(b"|")
    return h.hexdigest()


def _commitments_equal(a: MultilinearCommitment, b: MultilinearCommitment) -> bool:
    return (
        a.hypercube_root == b.hypercube_root
        and a.num_vars == b.num_vars
        and a.num_mask_vars == b.num_mask_vars
        and a.original_shape == b.original_shape
        and a.fri_commitment.lde_root == b.fri_commitment.lde_root
        and a.fri_commitment.degree_bound == b.fri_commitment.degree_bound
        and a.fri_commitment.blowup_factor == b.fri_commitment.blowup_factor
        and a.fri_commitment.domain_size == b.fri_commitment.domain_size
    )


@dataclass(frozen=True)
class PipelineCommitment:
    """Public commitment to an ordered multi-stage JAX model pipeline."""

    pipeline_root: str
    stage_names: list[str]
    stage_commitments: list[ModelCommitment]
    quant_config: QuantConfig
    total_parameters: int
    security_profile: str | None = None

    def to_bytes(self) -> bytes:
        from zkjax.serialization import serialize_pipeline_commitment

        return serialize_pipeline_commitment(self)

    @classmethod
    def from_bytes(cls, data: bytes) -> "PipelineCommitment":
        from zkjax.serialization import deserialize_pipeline_commitment

        return deserialize_pipeline_commitment(data)


@dataclass
class ProverPipelineState:
    """Prover handle holding per-stage committed weight trees and model functions."""

    pipeline_commitment: PipelineCommitment
    stage_fns: list[Callable[..., Any]]
    stage_params: list[Any]
    stage_prover_states: list[ProverModelState]
    zk_blinding: bool = True
    blowup_factor: int = 4
    num_queries: int = 4
    pow_bits: int = 0
    challenge_field: str = "fp4"
    batched_pcs: bool = True
    security_level: str | None = None


@dataclass(frozen=True)
class ChainedZKReceipt:
    """Verifiable proof chain linking `L` streamed stages without revealing hidden activations."""

    pipeline_commitment: PipelineCommitment
    stage_receipts: list[ZKReceipt]
    boundary_mode: str  # "private" or "public"
    privacy_mode: str  # "full_zk" or "weights_only" (applies to initial stage input)
    final_outputs: list[np.ndarray]
    stage_prove_times_ms: list[float]
    total_prove_time_ms: float

    def to_bytes(self) -> bytes:
        from zkjax.serialization import serialize_chained_receipt

        return serialize_chained_receipt(self)

    @classmethod
    def from_bytes(cls, data: bytes) -> "ChainedZKReceipt":
        from zkjax.serialization import deserialize_chained_receipt

        return deserialize_chained_receipt(data)

    def proof_size_bytes(self) -> int:
        return len(self.to_bytes())

    def summary(self) -> str:
        min_rate = min(
            (r.gkr_proof.blowup_factor for r in self.stage_receipts),
            default=4,
        )
        return (
            f"ChainedZKReceipt(stages={len(self.stage_receipts)}, "
            f"boundary={self.boundary_mode}, privacy={self.privacy_mode}, "
            f"blowup={min_rate}, prove={self.total_prove_time_ms:.1f}ms)"
        )


@dataclass(frozen=True)
class PipelineVerificationReport:
    """Verification summary across all stages and cryptographic inter-layer boundary links."""

    valid: bool
    pipeline_root: str
    boundary_mode: str
    num_stages: int
    stage_reports: list[VerificationReport]
    boundary_links_verified: int
    verify_time_ms: float
    min_soundness_bits_rate: float = 0.0
    min_soundness_bits_johnson: float = 0.0
    failure_reason: str | None = None

    def __bool__(self) -> bool:
        return self.valid

    def summary(self) -> str:
        status = "VALID" if self.valid else f"INVALID ({self.failure_reason})"
        return (
            f"PipelineVerificationReport({status}, stages={self.num_stages}, "
            f"links={self.boundary_links_verified}, boundary={self.boundary_mode}, "
            f"min_rate={self.min_soundness_bits_rate:.1f}b, time={self.verify_time_ms:.1f}ms)"
        )


class VerifiablePipeline:
    """Streamed layer-by-layer GKR + BaseFold prover & verifier for deep AI models."""

    @staticmethod
    def commit(
        stages: Sequence[tuple[str, Callable[..., Any], Any]],
        sample_input: jax.Array,
        *,
        quant_config: QuantConfig | None = None,
        security_level: str | SecurityProfile | None = None,
        blowup_factor: int | None = None,
        num_queries: int | None = None,
        pow_bits: int | None = None,
        challenge_field: str | None = None,
        zk_blinding: bool | None = None,
        batched_pcs: bool | None = None,
        zk_seed: int | None = None,
        interpret: bool | None = None,
    ) -> ProverPipelineState:
        """Trace and commit every stage independently while propagating exact sample shapes."""
        if not stages:
            raise ValueError("VerifiablePipeline requires at least 1 stage.")

        prof = resolve_security_profile(security_level) if security_level is not None else None
        qcfg = quant_config or QuantConfig()
        eff_blowup = blowup_factor if blowup_factor is not None else (prof.blowup_factor if prof is not None else 4)
        eff_queries = num_queries if num_queries is not None else (prof.num_queries if prof is not None else 4)
        eff_pow = pow_bits if pow_bits is not None else (prof.pow_bits if prof is not None else 0)
        eff_cf = challenge_field if challenge_field is not None else (prof.challenge_field if prof is not None else "fp4")
        eff_batched = batched_pcs if batched_pcs is not None else (prof.batched_pcs if prof is not None else True)
        eff_blind = zk_blinding if zk_blinding is not None else (prof.zk_blinding if prof is not None else True)
        base_seed = zk_seed if zk_seed is not None else (secrets.randbits(62) | 1 if eff_blind else None)

        stage_names: list[str] = []
        stage_fns: list[Callable[..., Any]] = []
        stage_params: list[Any] = []
        stage_prover_states: list[ProverModelState] = []
        stage_commitments: list[ModelCommitment] = []
        total_params = 0

        cur_sample = sample_input
        for idx, (name, fn, params) in enumerate(stages):
            stage_seed = _derive_child_seed(base_seed, f"pipeline_stage_{name}", idx)
            st = commit_model(
                fn,
                params,
                cur_sample,
                quant_config=qcfg,
                interpret=interpret,
                zk_seed=stage_seed,
                zk_blinding=eff_blind,
                num_queries=eff_queries,
                blowup_factor=eff_blowup,
                security_level=prof,
            )
            if len(st.public_commitment.circuit.input_wires) != 1:
                raise ValueError(
                    f"Pipeline stage {name!r} must have 1 input wire, got {st.public_commitment.circuit.input_wires}"
                )
            if len(st.public_commitment.circuit.output_wires) != 1:
                raise ValueError(
                    f"Pipeline stage {name!r} must have 1 output wire, got {st.public_commitment.circuit.output_wires}"
                )
            stage_names.append(name)
            stage_fns.append(fn)
            stage_params.append(params)
            stage_prover_states.append(st)
            stage_commitments.append(st.public_commitment)
            total_params += st.public_commitment.num_parameters
            cur_sample = fn(params, cur_sample)

        p_root = _compute_pipeline_root(stage_names, stage_commitments, qcfg)
        pipe_comm = PipelineCommitment(
            pipeline_root=p_root,
            stage_names=stage_names,
            stage_commitments=stage_commitments,
            quant_config=qcfg,
            total_parameters=total_params,
            security_profile=prof.name if prof is not None else None,
        )
        return ProverPipelineState(
            pipeline_commitment=pipe_comm,
            stage_fns=stage_fns,
            stage_params=stage_params,
            stage_prover_states=stage_prover_states,
            zk_blinding=eff_blind,
            blowup_factor=eff_blowup,
            num_queries=eff_queries,
            pow_bits=eff_pow,
            challenge_field=eff_cf,
            batched_pcs=eff_batched,
            security_level=prof.name if prof is not None else None,
        )

    @staticmethod
    def prove(
        state: ProverPipelineState,
        inputs: jax.Array,
        *,
        privacy_mode: str = "full_zk",
        boundary_mode: str = "private",
        zk_seed: int | None = None,
        interpret: bool | None = None,
    ) -> ChainedZKReceipt:
        """Stream-prove all stages `0 .. L-1`, releasing hidden witness trees per layer."""
        if privacy_mode not in ("full_zk", "weights_only"):
            raise ValueError(f"Unsupported privacy_mode={privacy_mode!r}")
        if boundary_mode not in ("private", "public"):
            raise ValueError(f"Unsupported boundary_mode={boundary_mode!r}")
        if boundary_mode == "private" and not state.zk_blinding:
            raise ValueError("boundary_mode='private' requires zk_blinding=True on VerifiablePipeline.commit().")

        t0 = time.perf_counter()
        num_stages = len(state.stage_prover_states)
        base_seed = zk_seed if zk_seed is not None else (secrets.randbits(62) | 1 if state.zk_blinding else None)

        stage_receipts: list[ZKReceipt] = []
        stage_times: list[float] = []
        prev_out_state: dict[str, CommittedTensorState] | None = None
        prev_out_quant: jax.Array | None = None
        final_outputs: list[np.ndarray] = []

        for idx in range(num_stages):
            is_last = idx == (num_stages - 1)
            fn = state.stage_fns[idx]
            params = state.stage_params[idx]
            p_state = state.stage_prover_states[idx]
            stage_seed = _derive_child_seed(base_seed, f"prove_stage_{idx}", idx)

            if boundary_mode == "private":
                stage_priv = privacy_mode if idx == 0 else "full_zk"
                priv_out = not is_last
                pre_in = prev_out_state
                raw_in = {"in:0": prev_out_quant} if prev_out_quant is not None else None
            else:
                stage_priv = privacy_mode if idx == 0 else "weights_only"
                priv_out = False
                pre_in = None
                raw_in = {"in:0": prev_out_quant} if prev_out_quant is not None else None

            out_tree, receipt, out_states, out_quant_map = _prove_with_states(
                fn,
                params,
                inputs,
                prover_state=p_state,
                privacy=stage_priv,
                num_queries=state.num_queries,
                interpret=interpret,
                zk_seed=stage_seed,
                challenge_field=state.challenge_field,
                batched_pcs=state.batched_pcs,
                zk_blinding=state.zk_blinding,
                blowup_factor=state.blowup_factor,
                pow_bits=state.pow_bits,
                private_outputs=priv_out,
                precommitted_inputs=pre_in,
                raw_field_inputs=raw_in,
            )
            stage_receipts.append(receipt)
            stage_times.append(receipt.prove_time_ms)

            # Release prior stage witness state immediately to maintain O(1) stage RAM
            prev_out_state = None
            prev_out_quant = None
            if not is_last:
                out_w = p_state.public_commitment.circuit.output_wires[0]
                prev_out_quant = out_quant_map[out_w]
                if boundary_mode == "private":
                    prev_out_state = {"in:0": out_states[out_w]}
                del out_states
            else:
                final_outputs = list(receipt.dequantized_outputs)

        total_ms = (time.perf_counter() - t0) * 1000.0
        return ChainedZKReceipt(
            pipeline_commitment=state.pipeline_commitment,
            stage_receipts=stage_receipts,
            boundary_mode=boundary_mode,
            privacy_mode=privacy_mode,
            final_outputs=final_outputs,
            stage_prove_times_ms=stage_times,
            total_prove_time_ms=total_ms,
        )

    @staticmethod
    def verify(
        receipt: ChainedZKReceipt,
        *,
        expected_pipeline_commitment: PipelineCommitment | None = None,
        public_inputs: Any = None,
        min_soundness_bits: float | None = None,
        interpret: bool | None = None,
    ) -> PipelineVerificationReport:
        """Verify every stage proof and cryptographically check all adjacent boundary links."""
        t0 = time.perf_counter()
        pipe_comm = expected_pipeline_commitment or receipt.pipeline_commitment
        num_stages = len(pipe_comm.stage_commitments)

        def _fail(reason: str, stage_reps: list[VerificationReport], links_ok: int = 0) -> PipelineVerificationReport:
            return PipelineVerificationReport(
                valid=False,
                pipeline_root=pipe_comm.pipeline_root,
                boundary_mode=receipt.boundary_mode,
                num_stages=num_stages,
                stage_reports=stage_reps,
                boundary_links_verified=links_ok,
                verify_time_ms=(time.perf_counter() - t0) * 1000.0,
                failure_reason=reason,
            )

        recomputed_root = _compute_pipeline_root(
            pipe_comm.stage_names, pipe_comm.stage_commitments, pipe_comm.quant_config
        )
        if recomputed_root != pipe_comm.pipeline_root:
            return _fail("PipelineCommitment root hash mismatch.", [])
        if receipt.pipeline_commitment.pipeline_root != pipe_comm.pipeline_root:
            return _fail("Receipt pipeline_root does not match expected PipelineCommitment.", [])
        if receipt.boundary_mode not in ("private", "public"):
            return _fail(f"Invalid boundary_mode {receipt.boundary_mode!r}.", [])
        if num_stages == 0 or len(receipt.stage_receipts) != num_stages:
            return _fail("Stage receipt count does not match PipelineCommitment.", [])

        exp_profile = pipe_comm.security_profile
        stage_reports: list[VerificationReport] = []
        for idx, (s_comm, s_rec) in enumerate(zip(pipe_comm.stage_commitments, receipt.stage_receipts)):
            is_last = idx == (num_stages - 1)
            expected_priv_out = (receipt.boundary_mode == "private") and (not is_last)
            if s_rec.gkr_proof.private_outputs != expected_priv_out:
                return _fail(
                    f"Stage {idx} private_outputs={s_rec.gkr_proof.private_outputs} violates boundary_mode={receipt.boundary_mode!r}.",
                    stage_reports,
                )
            rep = verify(
                s_rec,
                model_commitment=s_comm,
                public_inputs=public_inputs if idx == 0 else None,
                interpret=interpret,
                min_soundness_bits=min_soundness_bits,
                expected_security_level=exp_profile,
            )
            stage_reports.append(rep)
            if not rep.valid:
                return _fail(f"Stage {idx} failed verification: {rep.reason}", stage_reports)

        # Verify cryptographic boundary bindings between every adjacent pair (i, i+1)
        links_verified = 0
        p = pipe_comm.quant_config.field.modulus
        for idx in range(num_stages - 1):
            cur_rec = receipt.stage_receipts[idx]
            nxt_rec = receipt.stage_receipts[idx + 1]
            cur_out_w = pipe_comm.stage_commitments[idx].circuit.output_wires[0]
            nxt_in_w = pipe_comm.stage_commitments[idx + 1].circuit.input_wires[0]

            if receipt.boundary_mode == "private":
                if cur_rec.gkr_proof.public_outputs_field or cur_rec.dequantized_outputs:
                    return _fail(f"Private boundary leak in stage {idx} outputs.", stage_reports, links_verified)
                if nxt_rec.public_inputs_quantized is not None or nxt_rec.privacy_mode != "full_zk":
                    return _fail(f"Private boundary leak in stage {idx + 1} inputs.", stage_reports, links_verified)
                if cur_out_w not in cur_rec.gkr_proof.wire_commitments:
                    return _fail(f"Stage {idx} missing private output commitment.", stage_reports, links_verified)
                if nxt_in_w not in nxt_rec.gkr_proof.wire_commitments or nxt_in_w not in nxt_rec.input_commitments:
                    return _fail(f"Stage {idx + 1} missing bound input commitment.", stage_reports, links_verified)

                c_out = cur_rec.gkr_proof.wire_commitments[cur_out_w]
                c_in_gkr = nxt_rec.gkr_proof.wire_commitments[nxt_in_w]
                c_in_rec = nxt_rec.input_commitments[nxt_in_w]
                if not _commitments_equal(c_out, c_in_gkr) or not _commitments_equal(c_out, c_in_rec):
                    return _fail(
                        f"Boundary commitment mismatch between stage {idx} output and stage {idx + 1} input.",
                        stage_reports,
                        links_verified,
                    )
            else:
                if nxt_rec.public_inputs_quantized is None or nxt_in_w not in nxt_rec.public_inputs_quantized:
                    return _fail(f"Public boundary missing inputs on stage {idx + 1}.", stage_reports, links_verified)
                pub_out_vals = cur_rec.gkr_proof.public_outputs_field.get(cur_out_w)
                nxt_in_arr = np.asarray(nxt_rec.public_inputs_quantized[nxt_in_w], dtype=np.int64)
                out_shape = cur_rec.gkr_proof.wire_orig_shapes.get(cur_out_w)
                if pub_out_vals is None or out_shape != tuple(nxt_in_arr.shape):
                    return _fail(f"Public boundary shape mismatch at stage {idx} -> {idx + 1}.", stage_reports, links_verified)
                nxt_flat = [int(v) % p for v in nxt_in_arr.reshape(-1)]
                if pub_out_vals != nxt_flat:
                    return _fail(
                        f"Public boundary activation mismatch between stage {idx} and {idx + 1}.",
                        stage_reports,
                        links_verified,
                    )
            links_verified += 1

        # Verify top-level final_outputs match final verified stage
        last_rec = receipt.stage_receipts[-1]
        if len(receipt.final_outputs) != len(last_rec.dequantized_outputs):
            return _fail("Final output count mismatch.", stage_reports, links_verified)
        for a, b in zip(receipt.final_outputs, last_rec.dequantized_outputs):
            if not np.allclose(a, b, atol=1e-9):
                return _fail("Top-level final_outputs mismatch last verified stage.", stage_reports, links_verified)

        min_rate = min(r.total_soundness_bits_rate for r in stage_reports)
        min_johnson = min(r.total_soundness_bits_johnson for r in stage_reports)
        return PipelineVerificationReport(
            valid=True,
            pipeline_root=pipe_comm.pipeline_root,
            boundary_mode=receipt.boundary_mode,
            num_stages=num_stages,
            stage_reports=stage_reports,
            boundary_links_verified=links_verified,
            verify_time_ms=(time.perf_counter() - t0) * 1000.0,
            min_soundness_bits_rate=min_rate,
            min_soundness_bits_johnson=min_johnson,
        )
