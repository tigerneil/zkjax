"""High-level Transparent AI API for verifiable JAX model inference and weight provenance."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import secrets
import time
from typing import Any, Callable, Sequence
import jax
import jax.numpy as jnp
import numpy as np

from zkjax.pcs.fri import (
    CommittedTensorState,
    MultilinearCommitment,
    _derive_child_seed,
    commit_multilinear,
)
from zkjax.proofs.gkr import (
    GKRCircuitProof,
    ZKCircuit,
    pad_tensor_for_mle,
    prove_gkr_circuit,
    prove_gkr_circuit_with_states,
    verify_gkr_circuit,
)
from zkjax.quantization import QuantConfig
from zkjax.soundness import SecurityProfile, analyze_circuit_soundness, resolve_security_profile
from zkjax.tracer.compiler import CompiledZKModel, compile_jax_to_zk_circuit


def _compute_model_root(
    circuit_hash: bytes,
    weight_commitments: dict[str, MultilinearCommitment],
    quant_config: QuantConfig,
) -> str:
    """Compute a canonical hex root binding circuit topology, quant spec, and weight roots."""
    h = hashlib.blake2b(digest_size=32)
    h.update(b"zkjax-model-commitment-v3|")
    h.update(circuit_hash)
    h.update(
        f"|{quant_config.field.name}:{quant_config.frac_bits}:{quant_config.table_bits}|".encode(
            "utf-8"
        )
    )
    for name in sorted(weight_commitments.keys()):
        comm = weight_commitments[name]
        h.update(name.encode("utf-8"))
        h.update(np.asarray([comm.num_vars, comm.num_mask_vars], dtype=np.int64).tobytes())
        h.update(np.asarray(comm.hypercube_root, dtype=np.int64).tobytes())
        h.update(np.asarray(comm.fri_commitment.lde_root, dtype=np.int64).tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class ModelCommitment:
    """Public cryptographic commitment to an AI model's architecture and weights."""

    model_root: str
    circuit: ZKCircuit
    weight_commitments: dict[str, MultilinearCommitment]
    quant_config: QuantConfig
    num_parameters: int

    def to_bytes(self) -> bytes:
        from zkjax.serialization import serialize_model_commitment

        return serialize_model_commitment(self)

    @classmethod
    def from_bytes(cls, data: bytes) -> "ModelCommitment":
        from zkjax.serialization import deserialize_model_commitment

        return deserialize_model_commitment(data)


@dataclass
class ProverModelState:
    """Prover-side handle holding both the public `ModelCommitment` and secret witness trees."""

    public_commitment: ModelCommitment
    compiled: CompiledZKModel
    weight_states: dict[str, CommittedTensorState]
    zk_seed: int | None = None
    zk_blinding: bool = False
    blowup_factor: int = 4
    security_level: str | None = None


@dataclass(frozen=True)
class ZKReceipt:
    """Self-contained Zero-Knowledge Proof Receipt for a Transparent AI inference execution."""

    model_commitment: ModelCommitment
    privacy_mode: str  # "weights_only" or "full_zk"
    gkr_proof: GKRCircuitProof
    dequantized_outputs: list[np.ndarray]
    input_commitments: dict[str, MultilinearCommitment]
    public_inputs_quantized: dict[str, jax.Array] | None = None
    prove_time_ms: float = 0.0

    def to_bytes(self) -> bytes:
        from zkjax.serialization import serialize_receipt

        return serialize_receipt(self)

    @classmethod
    def from_bytes(cls, data: bytes) -> "ZKReceipt":
        from zkjax.serialization import deserialize_receipt

        return deserialize_receipt(data)


@dataclass(frozen=True)
class VerificationReport:
    """Detailed verification result and soundness metrics for a `ZKReceipt`."""

    valid: bool
    model_root: str
    circuit_hash_hex: str
    num_gates_verified: int
    verify_time_ms: float
    proof_size_bytes: int = 0
    num_pcs_openings: int = 0
    soundness_bits_fp: float = 0.0
    soundness_bits_fp4: float = 0.0
    pcs_query_bits: float = 0.0
    reason: str = "OK"
    challenge_field: str = "fp4"
    batched_pcs: bool = True
    active_soundness_bits: float = 0.0
    num_eval_claims: int = 0
    zk_blinding_enabled: bool = False
    blowup_factor: int = 4
    pow_bits: int = 0
    total_soundness_bits_rate: float = 0.0
    total_soundness_bits_johnson: float = 0.0
    private_outputs: bool = False

    def __bool__(self) -> bool:
        return self.valid

    def summary(self) -> str:
        status = "VALID" if self.valid else f"INVALID ({self.reason})"
        return (
            f"VerificationReport({status}, gates={self.num_gates_verified}, "
            f"rate={self.total_soundness_bits_rate:.1f}b, johnson={self.total_soundness_bits_johnson:.1f}b, "
            f"blowup={self.blowup_factor}, pow={self.pow_bits}b, "
            f"size={self.proof_size_bytes}B, time={self.verify_time_ms:.1f}ms)"
        )


def _infer_num_queries_from_proof(proof: GKRCircuitProof, fallback: int = 4) -> int:
    counts: list[int] = []
    for bp in proof.batched_openings.values():
        counts.append(len(bp.layer0_tree_openings))
    for ops in proof.leaf_wire_openings.values():
        for op in ops:
            counts.append(len(op.query_openings))
    for gp in proof.gate_proofs:
        for op in gp.claim_openings:
            counts.append(len(op.query_openings))
        for op in gp.wire_openings.values():
            counts.append(len(op.query_openings))
    if not counts:
        return fallback
    first = counts[0]
    if any(c != first for c in counts):
        return -1
    return first


def _model_blowup_factor(comm: ModelCommitment, fallback: int = 4) -> int:
    for wc in comm.weight_commitments.values():
        return wc.fri_commitment.blowup_factor
    return fallback


def commit_model(
    fn: Callable[..., Any],
    params: Any,
    *sample_inputs: jax.Array,
    quant_config: QuantConfig | None = None,
    interpret: bool | None = None,
    zk_seed: int | None = None,
    zk_blinding: bool | None = None,
    num_queries: int | None = None,
    blowup_factor: int | None = None,
    security_level: str | SecurityProfile | None = None,
) -> ProverModelState:
    """Compile a JAX model and commit to its private weights via Pallas BaseFold/Poseidon2."""
    profile = resolve_security_profile(security_level) if security_level is not None else None
    eff_blowup = profile.blowup_factor if (blowup_factor is None and profile is not None) else (4 if blowup_factor is None else blowup_factor)
    eff_queries = profile.num_queries if (num_queries is None and profile is not None) else (4 if num_queries is None else num_queries)
    eff_blinding = (profile.zk_blinding if profile is not None else False) if zk_blinding is None else zk_blinding

    qcfg = quant_config or QuantConfig()
    compiled = compile_jax_to_zk_circuit(fn, params, *sample_inputs, quant_config=qcfg)

    effective_seed = zk_seed
    if eff_blinding and effective_seed is None:
        effective_seed = secrets.randbits(62) | 1

    weight_states: dict[str, CommittedTensorState] = {}
    weight_commitments: dict[str, MultilinearCommitment] = {}
    total_params = 0

    for idx, (w_name, w_val) in enumerate(compiled.quantized_weights.items()):
        total_params += int(np.prod(w_val.shape))
        padded_flat, _, _ = pad_tensor_for_mle(w_val, field=qcfg.field)
        w_seed = _derive_child_seed(effective_seed, f"weight_{w_name}", idx)
        st = commit_multilinear(
            padded_flat,
            blowup_factor=eff_blowup,
            field=qcfg.field,
            interpret=interpret,
            zk_seed=w_seed,
            zk_blinding=eff_blinding,
            num_queries=eff_queries,
        )
        weight_states[w_name] = st
        weight_commitments[w_name] = st.commitment

    c_hash = compiled.circuit.circuit_digest()
    model_root = _compute_model_root(c_hash, weight_commitments, qcfg)

    pub_comm = ModelCommitment(
        model_root=model_root,
        circuit=compiled.circuit,
        weight_commitments=weight_commitments,
        quant_config=qcfg,
        num_parameters=total_params,
    )
    return ProverModelState(
        public_commitment=pub_comm,
        compiled=compiled,
        weight_states=weight_states,
        zk_seed=effective_seed,
        zk_blinding=eff_blinding,
        blowup_factor=eff_blowup,
        security_level=profile.name if profile is not None else None,
    )


def _prove_with_states(
    fn: Callable[..., Any],
    params: Any,
    *inputs: jax.Array,
    prover_state: ProverModelState | None = None,
    quant_config: QuantConfig | None = None,
    privacy: str = "weights_only",
    num_queries: int | None = None,
    interpret: bool | None = None,
    zk_seed: int | None = None,
    challenge_field: str | None = None,
    batched_pcs: bool | None = None,
    zk_blinding: bool | None = None,
    blowup_factor: int | None = None,
    pow_bits: int | None = None,
    security_level: str | SecurityProfile | None = None,
    private_outputs: bool = False,
    precommitted_inputs: dict[str, CommittedTensorState] | None = None,
    raw_field_inputs: dict[str, jax.Array] | None = None,
) -> tuple[Any, ZKReceipt, dict[str, CommittedTensorState], dict[str, jax.Array]]:
    """Internal proving entry point returning output states & quantized outputs for chaining."""
    t0 = time.perf_counter()
    prof = resolve_security_profile(security_level) if security_level is not None else None
    if prof is None and prover_state is not None and prover_state.security_level is not None:
        prof = resolve_security_profile(prover_state.security_level)

    eff_queries = (
        num_queries
        if num_queries is not None
        else (prof.num_queries if prof is not None else 4)
    )
    eff_challenge_field = (
        challenge_field
        if challenge_field is not None
        else (prof.challenge_field if prof is not None else "fp4")
    )
    eff_batched = (
        batched_pcs
        if batched_pcs is not None
        else (prof.batched_pcs if prof is not None else True)
    )
    eff_pow_bits = (
        pow_bits
        if pow_bits is not None
        else (prof.pow_bits if prof is not None else 0)
    )
    eff_blowup = (
        blowup_factor
        if blowup_factor is not None
        else (
            prover_state.blowup_factor
            if prover_state is not None
            else (prof.blowup_factor if prof is not None else 4)
        )
    )

    effective_seed = zk_seed
    if effective_seed is None and (privacy == "full_zk" or private_outputs):
        effective_seed = secrets.randbits(62) | 1

    if zk_blinding is None:
        if prof is not None:
            effective_blinding = prof.zk_blinding or (privacy == "full_zk") or (effective_seed is not None)
        else:
            effective_blinding = (privacy == "full_zk") or (effective_seed is not None)
    else:
        effective_blinding = zk_blinding

    qcfg = (
        prover_state.public_commitment.quant_config
        if prover_state is not None
        else (quant_config or QuantConfig())
    )
    if prover_state is None:
        prover_state = commit_model(
            fn,
            params,
            *inputs,
            quant_config=qcfg,
            interpret=interpret,
            zk_seed=effective_seed,
            zk_blinding=effective_blinding,
            num_queries=eff_queries,
            blowup_factor=eff_blowup,
            security_level=prof,
        )
    else:
        model_blowup = _model_blowup_factor(prover_state.public_commitment, fallback=prover_state.blowup_factor)
        if eff_blowup != model_blowup:
            raise ValueError(
                f"Requested blowup_factor={eff_blowup} mismatches committed model blowup_factor={model_blowup}."
            )
        if effective_seed is None:
            effective_seed = prover_state.zk_seed
        if zk_blinding is None:
            effective_blinding = prover_state.zk_blinding

    circuit = prover_state.public_commitment.circuit
    input_leaves, _ = jax.tree_util.tree_flatten(inputs)

    wire_inputs: dict[str, jax.Array] = dict(prover_state.compiled.quantized_weights)
    public_inputs_q: dict[str, jax.Array] = {}
    if raw_field_inputs is not None:
        for w_name, raw_val in raw_field_inputs.items():
            q_in = qcfg.field.to_field(jnp.asarray(raw_val))
            wire_inputs[w_name] = q_in
            public_inputs_q[w_name] = q_in
    else:
        for idx, leaf in enumerate(input_leaves):
            w_name = f"in:{idx}"
            q_in = qcfg.quantize(jnp.asarray(leaf))
            wire_inputs[w_name] = q_in
            public_inputs_q[w_name] = q_in

    merged_precommitted: dict[str, CommittedTensorState] = dict(prover_state.weight_states)
    if precommitted_inputs:
        for k_in, st_in in precommitted_inputs.items():
            merged_precommitted[k_in] = st_in

    wire_values, gkr_proof, output_states = prove_gkr_circuit_with_states(
        circuit,
        wire_inputs=wire_inputs,
        precommitted_states=merged_precommitted,
        num_queries=eff_queries,
        interpret=interpret,
        zk_seed=effective_seed,
        salt_inputs=(privacy == "full_zk"),
        challenge_field=eff_challenge_field,
        batched_pcs=eff_batched,
        zk_blinding=effective_blinding,
        blowup_factor=eff_blowup,
        pow_bits=eff_pow_bits,
        private_outputs=private_outputs,
    )

    dequant_outs: list[np.ndarray] = []
    if not private_outputs:
        for out_w in circuit.output_wires:
            dq = np.asarray(qcfg.dequantize(wire_values[out_w], scale_power=1))
            dequant_outs.append(dq)

    input_comms = {
        w_name: gkr_proof.wire_commitments[w_name] for w_name in circuit.input_wires
    }
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    receipt = ZKReceipt(
        model_commitment=prover_state.public_commitment,
        privacy_mode=privacy,
        gkr_proof=gkr_proof,
        dequantized_outputs=dequant_outs,
        input_commitments=input_comms,
        public_inputs_quantized=public_inputs_q if privacy == "weights_only" else None,
        prove_time_ms=elapsed_ms,
    )
    out_tree = (
        None
        if private_outputs
        else jax.tree_util.tree_unflatten(
            prover_state.compiled.out_treedef,
            [jnp.asarray(arr) for arr in dequant_outs],
        )
    )
    out_quant_map = {out_w: wire_values[out_w] for out_w in circuit.output_wires}
    return out_tree, receipt, output_states, out_quant_map


def prove(
    fn: Callable[..., Any],
    params: Any,
    *inputs: jax.Array,
    prover_state: ProverModelState | None = None,
    quant_config: QuantConfig | None = None,
    privacy: str = "weights_only",
    num_queries: int | None = None,
    interpret: bool | None = None,
    zk_seed: int | None = None,
    challenge_field: str | None = None,
    batched_pcs: bool | None = None,
    zk_blinding: bool | None = None,
    blowup_factor: int | None = None,
    pow_bits: int | None = None,
    security_level: str | SecurityProfile | None = None,
    private_outputs: bool = False,
) -> tuple[Any, ZKReceipt]:
    """Execute `fn(params, *inputs)` on Pallas and generate a verifiable `ZKReceipt`."""
    out_tree, receipt, _, _ = _prove_with_states(
        fn,
        params,
        *inputs,
        prover_state=prover_state,
        quant_config=quant_config,
        privacy=privacy,
        num_queries=num_queries,
        interpret=interpret,
        zk_seed=zk_seed,
        challenge_field=challenge_field,
        batched_pcs=batched_pcs,
        zk_blinding=zk_blinding,
        blowup_factor=blowup_factor,
        pow_bits=pow_bits,
        security_level=security_level,
        private_outputs=private_outputs,
    )
    return out_tree, receipt


def verify(
    receipt: ZKReceipt,
    model_commitment: ModelCommitment | None = None,
    public_inputs: Sequence[jax.Array] | jax.Array | None = None,
    num_queries: int | None = None,
    interpret: bool | None = None,
    min_soundness_bits: float | None = None,
    expected_security_level: str | SecurityProfile | None = None,
    expected_output_commitments: dict[str, MultilinearCommitment] | None = None,
) -> VerificationReport:
    """Cryptographically verify a `ZKReceipt` without access to private model weights."""
    t0 = time.perf_counter()
    target_comm = model_commitment or receipt.model_commitment
    circuit = target_comm.circuit
    qcfg = target_comm.quant_config
    proof = receipt.gkr_proof

    def _fail(reason_msg: str) -> VerificationReport:
        return VerificationReport(
            valid=False,
            model_root=target_comm.model_root,
            circuit_hash_hex=circuit.circuit_digest().hex(),
            num_gates_verified=0,
            verify_time_ms=(time.perf_counter() - t0) * 1000.0,
            reason=reason_msg,
            blowup_factor=proof.blowup_factor,
            pow_bits=proof.pow_bits,
            private_outputs=proof.private_outputs,
        )

    inferred_q = _infer_num_queries_from_proof(proof)
    if inferred_q < 0:
        return _fail("Inconsistent PCS query counts within proof.")
    eff_queries = inferred_q if num_queries is None else num_queries

    recomputed_root = _compute_model_root(
        circuit.circuit_digest(), target_comm.weight_commitments, qcfg
    )
    if recomputed_root != target_comm.model_root:
        return _fail("ModelCommitment root hash mismatch.")

    if receipt.model_commitment.model_root != target_comm.model_root:
        return _fail("Receipt model_root does not match expected ModelCommitment.")

    if expected_security_level is not None:
        exp_prof = resolve_security_profile(expected_security_level)
        if (
            eff_queries < exp_prof.num_queries
            or proof.blowup_factor < exp_prof.blowup_factor
            or proof.pow_bits < exp_prof.pow_bits
            or proof.challenge_field != exp_prof.challenge_field
            or proof.zk_blinding != exp_prof.zk_blinding
            or proof.batched_pcs != exp_prof.batched_pcs
        ):
            return _fail(f"Proof does not satisfy security profile {exp_prof.name!r}.")

    if proof.private_outputs:
        if proof.public_outputs_field or receipt.dequantized_outputs:
            return _fail("Private-output proof must not expose plaintext outputs.")
    else:
        for idx, out_w in enumerate(circuit.output_wires):
            orig_s = proof.wire_orig_shapes.get(out_w)
            if orig_s is None or out_w not in proof.public_outputs_field:
                return _fail(f"Missing output wire data for {out_w}.")
            field_arr = jnp.asarray(
                proof.public_outputs_field[out_w], dtype=jnp.int64
            ).reshape(orig_s)
            expected_dq = np.asarray(qcfg.dequantize(field_arr, scale_power=1))
            if idx >= len(receipt.dequantized_outputs) or not np.allclose(
                receipt.dequantized_outputs[idx], expected_dq, atol=1e-9
            ):
                return _fail("Dequantized output does not match verified field output.")

    pub_in_map: dict[str, jax.Array] | None = None
    if public_inputs is not None:
        in_leaves, _ = jax.tree_util.tree_flatten(public_inputs)
        pub_in_map = {
            f"in:{i}": qcfg.quantize(jnp.asarray(leaf))
            for i, leaf in enumerate(in_leaves)
        }
    elif receipt.privacy_mode == "weights_only" and receipt.public_inputs_quantized is not None:
        pub_in_map = receipt.public_inputs_quantized

    expected_comms = dict(target_comm.weight_commitments)
    for w_name, in_comm in receipt.input_commitments.items():
        expected_comms[w_name] = in_comm
    if expected_output_commitments:
        for w_name, out_comm in expected_output_commitments.items():
            expected_comms[w_name] = out_comm

    ok = verify_gkr_circuit(
        circuit=circuit,
        proof=proof,
        expected_commitments=expected_comms,
        public_inputs=pub_in_map,
        num_queries=eff_queries,
        interpret=interpret,
        blowup_factor=proof.blowup_factor,
        pow_bits=proof.pow_bits,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    analysis = analyze_circuit_soundness(
        circuit,
        proof,
        num_queries=eff_queries,
        blowup_factor=proof.blowup_factor,
        pow_bits=proof.pow_bits,
    )
    reason = "OK" if ok else "GKR / Sumcheck / LogUp / PCS verification failed."
    if ok and min_soundness_bits is not None and analysis.total_soundness_bits_rate < float(min_soundness_bits):
        ok = False
        reason = (
            f"Proof soundness {analysis.total_soundness_bits_rate:.2f} bits < "
            f"required minimum {float(min_soundness_bits):.2f} bits."
        )

    return VerificationReport(
        valid=ok,
        model_root=target_comm.model_root,
        circuit_hash_hex=circuit.circuit_digest().hex(),
        num_gates_verified=len(circuit.gates) if ok else 0,
        verify_time_ms=elapsed_ms,
        proof_size_bytes=analysis.proof_size_bytes,
        num_pcs_openings=analysis.num_pcs_openings,
        soundness_bits_fp=analysis.algebraic_bits_fp,
        soundness_bits_fp4=analysis.algebraic_bits_fp4,
        pcs_query_bits=analysis.pcs_query_bits_rate,
        reason=reason,
        challenge_field=analysis.challenge_field,
        batched_pcs=proof.batched_pcs,
        active_soundness_bits=analysis.active_algebraic_bits,
        num_eval_claims=analysis.num_eval_claims,
        zk_blinding_enabled=analysis.zk_blinding_enabled,
        blowup_factor=analysis.blowup_factor,
        pow_bits=analysis.pow_bits,
        total_soundness_bits_rate=analysis.total_soundness_bits_rate,
        total_soundness_bits_johnson=analysis.total_soundness_bits_johnson,
        private_outputs=proof.private_outputs,
    )


class VerifiableModel:
    """Wrapper returned by `@zkjax.verifiable` enabling `.commit()`, `.prove()`, and `.verify()`."""

    def __init__(
        self,
        fn: Callable[..., Any],
        quant_config: QuantConfig | None = None,
        privacy: str = "weights_only",
        num_queries: int | None = None,
        challenge_field: str | None = None,
        batched_pcs: bool | None = None,
        zk_blinding: bool | None = None,
        blowup_factor: int | None = None,
        pow_bits: int | None = None,
        security_level: str | SecurityProfile | None = None,
    ) -> None:
        prof = resolve_security_profile(security_level) if security_level is not None else None
        self.fn = fn
        self.quant_config = quant_config or QuantConfig()
        self.privacy = privacy
        self.security_level = prof
        self.num_queries = num_queries if num_queries is not None else (prof.num_queries if prof is not None else 4)
        self.challenge_field = challenge_field if challenge_field is not None else (prof.challenge_field if prof is not None else "fp4")
        self.batched_pcs = batched_pcs if batched_pcs is not None else (prof.batched_pcs if prof is not None else True)
        self.zk_blinding = zk_blinding if zk_blinding is not None else (prof.zk_blinding if prof is not None else None)
        self.blowup_factor = blowup_factor if blowup_factor is not None else (prof.blowup_factor if prof is not None else 4)
        self.pow_bits = pow_bits if pow_bits is not None else (prof.pow_bits if prof is not None else 0)

    def __call__(self, params: Any, *inputs: jax.Array) -> Any:
        return self.fn(params, *inputs)

    def commit(
        self,
        params: Any,
        *sample_inputs: jax.Array,
        interpret: bool | None = None,
        zk_seed: int | None = None,
        zk_blinding: bool | None = None,
    ) -> ProverModelState:
        use_blind = (
            zk_blinding
            if zk_blinding is not None
            else (
                self.zk_blinding
                if self.zk_blinding is not None
                else (self.privacy == "full_zk" or zk_seed is not None)
            )
        )
        return commit_model(
            self.fn,
            params,
            *sample_inputs,
            quant_config=self.quant_config,
            interpret=interpret,
            zk_seed=zk_seed,
            zk_blinding=use_blind,
            num_queries=self.num_queries,
            blowup_factor=self.blowup_factor,
            security_level=self.security_level,
        )

    def prove(
        self,
        params: Any,
        *inputs: jax.Array,
        prover_state: ProverModelState | None = None,
        interpret: bool | None = None,
        zk_seed: int | None = None,
        challenge_field: str | None = None,
        batched_pcs: bool | None = None,
        zk_blinding: bool | None = None,
        blowup_factor: int | None = None,
        pow_bits: int | None = None,
    ) -> tuple[Any, ZKReceipt]:
        return prove(
            self.fn,
            params,
            *inputs,
            prover_state=prover_state,
            quant_config=self.quant_config,
            privacy=self.privacy,
            num_queries=self.num_queries,
            interpret=interpret,
            zk_seed=zk_seed,
            challenge_field=challenge_field or self.challenge_field,
            batched_pcs=self.batched_pcs if batched_pcs is None else batched_pcs,
            zk_blinding=self.zk_blinding if zk_blinding is None else zk_blinding,
            blowup_factor=self.blowup_factor if blowup_factor is None else blowup_factor,
            pow_bits=self.pow_bits if pow_bits is None else pow_bits,
            security_level=self.security_level,
        )

    def verify(
        self,
        receipt: ZKReceipt,
        model_commitment: ModelCommitment | None = None,
        public_inputs: Any = None,
        interpret: bool | None = None,
        min_soundness_bits: float | None = None,
    ) -> VerificationReport:
        return verify(
            receipt,
            model_commitment=model_commitment,
            public_inputs=public_inputs,
            num_queries=self.num_queries,
            interpret=interpret,
            min_soundness_bits=min_soundness_bits,
            expected_security_level=self.security_level,
        )


def verifiable(
    fn: Callable[..., Any] | None = None,
    *,
    frac_bits: int = 6,
    table_bits: int = 11,
    privacy: str = "weights_only",
    num_queries: int | None = None,
    challenge_field: str | None = None,
    batched_pcs: bool | None = None,
    zk_blinding: bool | None = None,
    blowup_factor: int | None = None,
    pow_bits: int | None = None,
    security_level: str | SecurityProfile | None = None,
) -> Any:
    """Decorator transforming a JAX function `fn(params, *inputs)` into a `VerifiableModel`."""
    qcfg = QuantConfig(frac_bits=frac_bits, table_bits=table_bits)

    def wrap(f: Callable[..., Any]) -> VerifiableModel:
        return VerifiableModel(
            f,
            quant_config=qcfg,
            privacy=privacy,
            num_queries=num_queries,
            challenge_field=challenge_field,
            batched_pcs=batched_pcs,
            zk_blinding=zk_blinding,
            blowup_factor=blowup_factor,
            pow_bits=pow_bits,
            security_level=security_level,
        )

    if fn is not None:
        return wrap(fn)
    return wrap
