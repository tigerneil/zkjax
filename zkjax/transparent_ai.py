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
    verify_gkr_circuit,
)
from zkjax.quantization import QuantConfig
from zkjax.soundness import analyze_circuit_soundness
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

    def __bool__(self) -> bool:
        return self.valid


def commit_model(
    fn: Callable[..., Any],
    params: Any,
    *sample_inputs: jax.Array,
    quant_config: QuantConfig | None = None,
    interpret: bool | None = None,
    zk_seed: int | None = None,
    zk_blinding: bool = False,
    num_queries: int = 4,
) -> ProverModelState:
    """Compile a JAX model and commit to its private weights via Pallas BaseFold/Poseidon2."""
    qcfg = quant_config or QuantConfig()
    compiled = compile_jax_to_zk_circuit(fn, params, *sample_inputs, quant_config=qcfg)

    effective_seed = zk_seed
    if zk_blinding and effective_seed is None:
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
            field=qcfg.field,
            interpret=interpret,
            zk_seed=w_seed,
            zk_blinding=zk_blinding,
            num_queries=num_queries,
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
        zk_blinding=zk_blinding,
    )


def prove(
    fn: Callable[..., Any],
    params: Any,
    *inputs: jax.Array,
    prover_state: ProverModelState | None = None,
    quant_config: QuantConfig | None = None,
    privacy: str = "weights_only",
    num_queries: int = 4,
    interpret: bool | None = None,
    zk_seed: int | None = None,
    challenge_field: str = "fp4",
    batched_pcs: bool = True,
    zk_blinding: bool | None = None,
) -> tuple[Any, ZKReceipt]:
    """Execute `fn(params, *inputs)` on Pallas and generate a verifiable `ZKReceipt`."""
    t0 = time.perf_counter()
    effective_seed = zk_seed
    if effective_seed is None and privacy == "full_zk":
        effective_seed = secrets.randbits(62) | 1

    if zk_blinding is None:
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
            num_queries=num_queries,
        )
    else:
        if effective_seed is None:
            effective_seed = prover_state.zk_seed
        if zk_blinding is None:
            effective_blinding = prover_state.zk_blinding

    circuit = prover_state.public_commitment.circuit
    input_leaves, _ = jax.tree_util.tree_flatten(inputs)

    wire_inputs: dict[str, jax.Array] = dict(prover_state.compiled.quantized_weights)
    public_inputs_q: dict[str, jax.Array] = {}
    for idx, leaf in enumerate(input_leaves):
        w_name = f"in:{idx}"
        q_in = qcfg.quantize(jnp.asarray(leaf))
        wire_inputs[w_name] = q_in
        public_inputs_q[w_name] = q_in

    wire_values, gkr_proof = prove_gkr_circuit(
        circuit,
        wire_inputs=wire_inputs,
        precommitted_states=prover_state.weight_states,
        num_queries=num_queries,
        interpret=interpret,
        zk_seed=effective_seed,
        salt_inputs=(privacy == "full_zk"),
        challenge_field=challenge_field,
        batched_pcs=batched_pcs,
        zk_blinding=effective_blinding,
    )

    dequant_outs: list[np.ndarray] = []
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
    out_tree = jax.tree_util.tree_unflatten(
        prover_state.compiled.out_treedef,
        [jnp.asarray(arr) for arr in dequant_outs],
    )
    return out_tree, receipt


def verify(
    receipt: ZKReceipt,
    model_commitment: ModelCommitment | None = None,
    public_inputs: Sequence[jax.Array] | jax.Array | None = None,
    num_queries: int = 4,
    interpret: bool | None = None,
) -> VerificationReport:
    """Cryptographically verify a `ZKReceipt` without access to private model weights."""
    t0 = time.perf_counter()
    target_comm = model_commitment or receipt.model_commitment
    circuit = target_comm.circuit
    qcfg = target_comm.quant_config

    recomputed_root = _compute_model_root(
        circuit.circuit_digest(), target_comm.weight_commitments, qcfg
    )
    if recomputed_root != target_comm.model_root:
        return VerificationReport(
            valid=False,
            model_root=target_comm.model_root,
            circuit_hash_hex=circuit.circuit_digest().hex(),
            num_gates_verified=0,
            verify_time_ms=(time.perf_counter() - t0) * 1000.0,
            reason="ModelCommitment root hash mismatch.",
        )

    if receipt.model_commitment.model_root != target_comm.model_root:
        return VerificationReport(
            valid=False,
            model_root=target_comm.model_root,
            circuit_hash_hex=circuit.circuit_digest().hex(),
            num_gates_verified=0,
            verify_time_ms=(time.perf_counter() - t0) * 1000.0,
            reason="Receipt model_root does not match expected ModelCommitment.",
        )

    for idx, out_w in enumerate(circuit.output_wires):
        orig_s = receipt.gkr_proof.wire_orig_shapes.get(out_w)
        if orig_s is None:
            return VerificationReport(
                valid=False,
                model_root=target_comm.model_root,
                circuit_hash_hex=circuit.circuit_digest().hex(),
                num_gates_verified=0,
                verify_time_ms=(time.perf_counter() - t0) * 1000.0,
                reason=f"Missing output wire shape for {out_w}.",
            )
        field_arr = jnp.asarray(
            receipt.gkr_proof.public_outputs_field[out_w], dtype=jnp.int64
        ).reshape(orig_s)
        expected_dq = np.asarray(qcfg.dequantize(field_arr, scale_power=1))
        if idx >= len(receipt.dequantized_outputs) or not np.allclose(
            receipt.dequantized_outputs[idx], expected_dq, atol=1e-9
        ):
            return VerificationReport(
                valid=False,
                model_root=target_comm.model_root,
                circuit_hash_hex=circuit.circuit_digest().hex(),
                num_gates_verified=0,
                verify_time_ms=(time.perf_counter() - t0) * 1000.0,
                reason="Dequantized output does not match verified field output.",
            )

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

    ok = verify_gkr_circuit(
        circuit=circuit,
        proof=receipt.gkr_proof,
        expected_commitments=expected_comms,
        public_inputs=pub_in_map,
        num_queries=num_queries,
        interpret=interpret,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    analysis = analyze_circuit_soundness(
        circuit, receipt.gkr_proof, num_queries=num_queries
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
        reason="OK" if ok else "GKR / Sumcheck / LogUp / PCS verification failed.",
        challenge_field=analysis.challenge_field,
        batched_pcs=receipt.gkr_proof.batched_pcs,
        active_soundness_bits=analysis.active_algebraic_bits,
        num_eval_claims=analysis.num_eval_claims,
        zk_blinding_enabled=analysis.zk_blinding_enabled,
    )


class VerifiableModel:
    """Wrapper returned by `@zkjax.verifiable` enabling `.commit()`, `.prove()`, and `.verify()`."""

    def __init__(
        self,
        fn: Callable[..., Any],
        quant_config: QuantConfig | None = None,
        privacy: str = "weights_only",
        num_queries: int = 4,
        challenge_field: str = "fp4",
        batched_pcs: bool = True,
        zk_blinding: bool | None = None,
    ) -> None:
        self.fn = fn
        self.quant_config = quant_config or QuantConfig()
        self.privacy = privacy
        self.num_queries = num_queries
        self.challenge_field = challenge_field
        self.batched_pcs = batched_pcs
        self.zk_blinding = zk_blinding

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
        )

    def verify(
        self,
        receipt: ZKReceipt,
        model_commitment: ModelCommitment | None = None,
        public_inputs: Any = None,
        interpret: bool | None = None,
    ) -> VerificationReport:
        return verify(
            receipt,
            model_commitment=model_commitment,
            public_inputs=public_inputs,
            num_queries=self.num_queries,
            interpret=interpret,
        )


def verifiable(
    fn: Callable[..., Any] | None = None,
    *,
    frac_bits: int = 6,
    table_bits: int = 11,
    privacy: str = "weights_only",
    num_queries: int = 4,
    challenge_field: str = "fp4",
    batched_pcs: bool = True,
    zk_blinding: bool | None = None,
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
        )

    if fn is not None:
        return wrap(fn)
    return wrap
