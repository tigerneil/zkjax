"""Layered GKR + Sumcheck + LogUp + Batched Interleaved BaseFold Circuit Engine."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field as dc_field
import secrets
from typing import Any, Sequence
import jax
import jax.numpy as jnp
import numpy as np

from zkjax.fiat_shamir import FiatShamirTranscript
from zkjax.field import DEFAULT_FIELD, FP4, PrimeField, QuarticExtensionField
from zkjax.pallas_kernels.common import next_power_of_two
from zkjax.pallas_kernels.field_kernels import (
    pallas_field_add,
    pallas_field_mul,
    pallas_field_sub,
    pallas_matmul_mod,
)
from zkjax.pallas_kernels.sumcheck_kernels import (
    build_eq_table,
    build_eq_table_fp4,
    evaluate_mle,
    evaluate_mle_fp4,
    evaluate_mle_scalar,
    evaluate_mle_scalar_fp4,
)
from zkjax.pcs.fri import (
    BatchedMultilinearOpeningProof,
    CommittedTensorState,
    MultilinearCommitment,
    MultilinearOpeningProof,
    PackedCommittedState,
    PackedMultilinearCommitment,
    _derive_child_seed,
    commit_multilinear,
    commit_multilinear_packed,
    compute_zk_mask_vars,
    open_multilinear,
    open_multilinear_batch,
    verify_multilinear_batch,
    verify_multilinear_opening,
)
from zkjax.proofs.lookup import (
    DeferredLogUpProof,
    LogUpActivationProof,
    LogUpRangeProof,
    _avoid_range_collision_fp,
    _avoid_range_collision_fp4,
    compute_logup_act_reciprocals,
    compute_logup_range_reciprocals,
    compute_sparse_act_multiplicities,
    compute_sparse_range_multiplicities,
    prove_activation_lookup,
    prove_deferred_logup_sumcheck,
    prove_range_lookup,
    resolve_act_gamma,
    verify_activation_lookup,
    verify_deferred_logup_sumcheck,
    verify_range_lookup,
)
from zkjax.proofs.sumcheck import (
    MatMulSumcheckProof,
    SumcheckTripleProof,
    prove_matmul_sumcheck,
    prove_matmul_sumcheck_fp4,
    prove_sumcheck_triple,
    prove_sumcheck_triple_fp4,
    verify_matmul_sumcheck,
    verify_matmul_sumcheck_fp4,
    verify_sumcheck_triple,
    verify_sumcheck_triple_fp4,
)
from zkjax.quantization import QuantConfig


def pad_tensor_for_mle(
    tensor: jax.Array,
    field: PrimeField = DEFAULT_FIELD,
) -> tuple[jax.Array, tuple[int, ...], tuple[int, ...]]:
    """Pad a 1D or 2D tensor so each dimension is a power of 2 (`>= 2` when flattened)."""
    arr = field.to_field(tensor)
    orig_shape = tuple(arr.shape)
    if arr.ndim == 0:
        arr = arr.reshape(1)
        orig_shape = (1,)

    if arr.ndim == 1:
        n_pad = max(2, next_power_of_two(arr.shape[0]))
        padded = jnp.pad(arr, (0, n_pad - arr.shape[0]))
        return padded, orig_shape, (n_pad,)
    if arr.ndim == 2:
        m, n = arr.shape
        m_pad = max(2, next_power_of_two(m))
        n_pad = max(2, next_power_of_two(n))
        padded_2d = jnp.pad(arr, ((0, m_pad - m), (0, n_pad - n)))
        return padded_2d.reshape(-1), orig_shape, (m_pad, n_pad)

    lead = int(np.prod(arr.shape[:-1]))
    last = arr.shape[-1]
    arr_2d = arr.reshape(lead, last)
    m_pad = max(2, next_power_of_two(lead))
    n_pad = max(2, next_power_of_two(last))
    padded_2d = jnp.pad(arr_2d, ((0, m_pad - lead), (0, n_pad - last)))
    return padded_2d.reshape(-1), (lead, last), (m_pad, n_pad)


def _norm_elem(v: int | FP4, field: PrimeField, ext_field: QuarticExtensionField | None) -> int | FP4:
    p = field.modulus
    if ext_field is None:
        return int(v) % p  # type: ignore[arg-type]
    if isinstance(v, (tuple, list)):
        return (int(v[0]) % p, int(v[1]) % p, int(v[2]) % p, int(v[3]) % p)
    return (int(v) % p, 0, 0, 0)


def _norm_pt(
    pt: Sequence[int | FP4], field: PrimeField, ext_field: QuarticExtensionField | None
) -> list[int | FP4]:
    return [_norm_elem(c, field, ext_field) for c in pt]


def _e_zero(ext_field: QuarticExtensionField | None) -> int | FP4:
    return (0, 0, 0, 0) if ext_field is not None else 0


def _e_one(ext_field: QuarticExtensionField | None) -> int | FP4:
    return (1, 0, 0, 0) if ext_field is not None else 1


def _e_embed(x: int, field: PrimeField, ext_field: QuarticExtensionField | None) -> int | FP4:
    xv = int(x) % field.modulus
    return (xv, 0, 0, 0) if ext_field is not None else xv


def _e_add(a: int | FP4, b: int | FP4, field: PrimeField, ext_field: QuarticExtensionField | None) -> int | FP4:
    if ext_field is None:
        return (int(a) + int(b)) % field.modulus  # type: ignore[arg-type]
    return ext_field.scalar_add(_norm_elem(a, field, ext_field), _norm_elem(b, field, ext_field))  # type: ignore[arg-type]


def _e_sub(a: int | FP4, b: int | FP4, field: PrimeField, ext_field: QuarticExtensionField | None) -> int | FP4:
    if ext_field is None:
        return (int(a) - int(b)) % field.modulus  # type: ignore[arg-type]
    return ext_field.scalar_sub(_norm_elem(a, field, ext_field), _norm_elem(b, field, ext_field))  # type: ignore[arg-type]


def _e_mul(a: int | FP4, b: int | FP4, field: PrimeField, ext_field: QuarticExtensionField | None) -> int | FP4:
    if ext_field is None:
        return (int(a) * int(b)) % field.modulus  # type: ignore[arg-type]
    return ext_field.scalar_mul(_norm_elem(a, field, ext_field), _norm_elem(b, field, ext_field))  # type: ignore[arg-type]


def _e_eval_base_mle(
    table: jax.Array | np.ndarray,
    pt: Sequence[int | FP4],
    field: PrimeField,
    ext_field: QuarticExtensionField | None,
    interpret: bool | None = None,
) -> int | FP4:
    """Evaluate a base-field padded MLE at `pt` over F_p or F_{p^4}."""
    if ext_field is None:
        return evaluate_mle(
            jnp.asarray(table, dtype=jnp.int64),
            [int(x) for x in pt],  # type: ignore[arg-type]
            field=field,
            interpret=interpret,
        )
    if len(np.asarray(table).shape) == 1 and np.asarray(table).shape[0] <= 128:
        return evaluate_mle_scalar_fp4(table, pt, ext_field)  # type: ignore[arg-type]
    return evaluate_mle_fp4(
        jnp.asarray(table, dtype=jnp.int64), pt, ext_field, interpret=interpret  # type: ignore[arg-type]
    )


def _e_eval_small_scalar(
    table: np.ndarray,
    pt: Sequence[int | FP4],
    field: PrimeField,
    ext_field: QuarticExtensionField | None,
) -> int | FP4:
    """Fast pure-Python scalar MLE evaluator for verifier public outputs & masks."""
    if ext_field is None:
        return evaluate_mle_scalar(table, [int(x) for x in pt], field=field)
    return evaluate_mle_scalar_fp4(table, pt, ext_field=ext_field)  # type: ignore[arg-type]


def _e_absorb(
    transcript: FiatShamirTranscript,
    label: str,
    vals: Sequence[int | FP4],
    ext_field: QuarticExtensionField | None,
) -> None:
    if ext_field is None:
        transcript.absorb_ints(label, [int(v) for v in vals])  # type: ignore[arg-type]
    else:
        transcript.absorb_fp4(
            label,
            [
                v if isinstance(v, tuple) else (int(v), 0, 0, 0)  # type: ignore[arg-type]
                for v in vals
            ],
        )


def _e_squeeze(
    transcript: FiatShamirTranscript,
    count: int,
    label: str,
    ext_field: QuarticExtensionField | None,
) -> list[int | FP4]:
    if ext_field is None:
        return list(transcript.squeeze_challenges(count, label=label))
    return list(transcript.squeeze_challenges_fp4(count, label=label))


def _eval_prefix_mask_mle(
    orig_len: int,
    padded_len: int,
    r_coords: Sequence[int | FP4],
    field: PrimeField,
    ext_field: QuarticExtensionField | None = None,
) -> int | FP4:
    """Evaluate MLE of `1_{idx < orig_len}` over `{0,1}^{log2(padded_len)}`."""
    if orig_len == padded_len:
        return _e_one(ext_field)
    mask = np.zeros((padded_len,), dtype=np.int64)
    mask[:orig_len] = 1
    return _e_eval_small_scalar(mask, r_coords, field, ext_field)


def _build_valid_mask_table(
    orig_shape: tuple[int, ...], padded_shape: tuple[int, ...]
) -> jax.Array:
    """Build flattened Boolean hypercube validity indicator `1_{idx in orig_shape}`."""
    if len(padded_shape) == 1:
        n_orig = orig_shape[0]
        n_pad = padded_shape[0]
        return jnp.zeros((n_pad,), dtype=jnp.int64).at[:n_orig].set(1)
    m_orig, n_orig = orig_shape[0], orig_shape[1]
    m_pad, n_pad = padded_shape[0], padded_shape[1]
    ones = jnp.ones((m_orig, n_orig), dtype=jnp.int64)
    padded = jnp.pad(ones, ((0, m_pad - m_orig), (0, n_pad - n_orig)))
    return padded.reshape(-1)


def _eval_valid_mask_mle(
    orig_shape: tuple[int, ...],
    padded_shape: tuple[int, ...],
    point: Sequence[int | FP4],
    field: PrimeField,
    ext_field: QuarticExtensionField | None = None,
) -> int | FP4:
    """Evaluate `_build_valid_mask_table` MLE in factored O(M_pad + N_pad) time."""
    if len(padded_shape) == 1:
        return _eval_prefix_mask_mle(orig_shape[0], padded_shape[0], point, field, ext_field)
    m_orig, n_orig = orig_shape[0], orig_shape[1]
    m_pad, n_pad = padded_shape[0], padded_shape[1]
    v_m = m_pad.bit_length() - 1
    r_i = point[:v_m]
    r_j = point[v_m:]
    m_eval = _eval_prefix_mask_mle(m_orig, m_pad, r_i, field, ext_field)
    n_eval = _eval_prefix_mask_mle(n_orig, n_pad, r_j, field, ext_field)
    return _e_mul(m_eval, n_eval, field, ext_field)


def _project_broadcast_claim(
    op_orig_shape: tuple[int, ...],
    out_orig_shape: tuple[int, ...],
    out_padded_shape: tuple[int, ...],
    point: Sequence[int | FP4],
    field: PrimeField,
    ext_field: QuarticExtensionField | None = None,
) -> tuple[list[int | FP4], int | FP4]:
    """Project `point` on broadcast output `out` onto `op`'s padded MLE over F_p or F_{p^4}."""
    z = _e_zero(ext_field)
    one = _e_one(ext_field)

    if len(out_padded_shape) == 1:
        n_orig = out_orig_shape[0]
        n_pad = out_padded_shape[0]
        if op_orig_shape == (n_orig,):
            return list(point), one
        if op_orig_shape == (1,):
            mask = _eval_prefix_mask_mle(n_orig, n_pad, point, field, ext_field)
            return [z], mask
        raise ValueError(
            f"Unsupported 1D broadcast from {op_orig_shape} to {out_orig_shape}"
        )

    m_orig, n_orig = out_orig_shape[0], out_orig_shape[1]
    m_pad, n_pad = out_padded_shape[0], out_padded_shape[1]
    v_m = m_pad.bit_length() - 1
    r_i = list(point[:v_m])
    r_j = list(point[v_m:])

    if op_orig_shape == (m_orig, n_orig):
        return list(point), one
    if op_orig_shape == (n_orig,):
        mask = _eval_prefix_mask_mle(m_orig, m_pad, r_i, field, ext_field)
        return r_j, mask
    if op_orig_shape == (1, n_orig):
        mask = _eval_prefix_mask_mle(m_orig, m_pad, r_i, field, ext_field)
        return [z] + r_j, mask
    if op_orig_shape == (m_orig, 1):
        mask = _eval_prefix_mask_mle(n_orig, n_pad, r_j, field, ext_field)
        return r_i + [z], mask
    if op_orig_shape == (1,):
        m_mask = _eval_prefix_mask_mle(m_orig, m_pad, r_i, field, ext_field)
        n_mask = _eval_prefix_mask_mle(n_orig, n_pad, r_j, field, ext_field)
        return [z], _e_mul(m_mask, n_mask, field, ext_field)
    if op_orig_shape == (1, 1):
        m_mask = _eval_prefix_mask_mle(m_orig, m_pad, r_i, field, ext_field)
        n_mask = _eval_prefix_mask_mle(n_orig, n_pad, r_j, field, ext_field)
        return [z, z], _e_mul(m_mask, n_mask, field, ext_field)

    raise ValueError(
        f"Unsupported 2D broadcast from {op_orig_shape} to {out_orig_shape}"
    )


def _pad_shape_from_orig(orig_s: tuple[int, ...]) -> tuple[int, ...]:
    if len(orig_s) == 0:
        return (2,)
    if len(orig_s) == 1:
        return (max(2, next_power_of_two(orig_s[0])),)
    if len(orig_s) == 2:
        return (max(2, next_power_of_two(orig_s[0])), max(2, next_power_of_two(orig_s[1])))
    lead = int(np.prod(orig_s[:-1]))
    return (max(2, next_power_of_two(lead)), max(2, next_power_of_two(orig_s[-1])))


def _validate_circuit_wire_shapes(
    circuit: ZKCircuit,
    wire_orig_shapes: dict[str, tuple[int, ...]],
    wire_padded_shapes: dict[str, tuple[int, ...]],
) -> bool:
    """Independently verify `wire_orig_shapes` and `wire_padded_shapes` across all circuit gates."""
    shapes: dict[str, tuple[int, ...]] = {}
    for w in circuit.input_wires + circuit.weight_wires:
        if w not in wire_orig_shapes or w not in wire_padded_shapes:
            return False
        orig_s = tuple(wire_orig_shapes[w])
        if any(d <= 0 for d in orig_s):
            return False
        if wire_padded_shapes[w] != _pad_shape_from_orig(orig_s):
            return False
        shapes[w] = orig_s

    for gate in circuit.gates:
        if any(inp not in shapes for inp in gate.inputs):
            return False
        out_w = gate.output
        if out_w not in wire_orig_shapes or out_w not in wire_padded_shapes:
            return False
        actual_orig = tuple(wire_orig_shapes[out_w])
        if gate.op == "matmul":
            a_s, b_s = shapes[gate.inputs[0]], shapes[gate.inputs[1]]
            a_1d, b_1d = len(a_s) == 1, len(b_s) == 1
            if a_1d and b_1d:
                exp_orig: tuple[int, ...] = (1,)
            elif a_1d:
                exp_orig = (b_s[1],)
            elif b_1d:
                exp_orig = (a_s[0],)
            else:
                exp_orig = (a_s[0], b_s[1])
        elif gate.op in ("add", "sub", "mul"):
            exp_orig = tuple(jnp.broadcast_shapes(shapes[gate.inputs[0]], shapes[gate.inputs[1]]))
        elif gate.op in ("scalar_mul", "rescale", "activation"):
            exp_orig = shapes[gate.inputs[0]]
        elif gate.op == "transpose":
            a_s = shapes[gate.inputs[0]]
            if len(a_s) != 2:
                return False
            exp_orig = (a_s[1], a_s[0])
        elif gate.op == "expand_col":
            a_s = shapes[gate.inputs[0]]
            if len(a_s) != 1:
                return False
            exp_orig = (a_s[0], 1)
        elif gate.op == "squeeze_col":
            a_s = shapes[gate.inputs[0]]
            if len(a_s) != 2 or a_s[1] != 1:
                return False
            exp_orig = (a_s[0],)
        elif gate.op == "reduce_sum":
            a_s = shapes[gate.inputs[0]]
            exp_orig = (1,) if len(a_s) == 1 else (a_s[0],)
        elif gate.op == "slice_cols":
            a_s = shapes[gate.inputs[0]]
            start = int(gate.params["start"])
            width = int(gate.params["width"])
            if width < 1 or (width & (width - 1)) != 0 or start < 0 or start % width != 0:
                return False
            if start + width > a_s[-1]:
                return False
            exp_orig = (width,) if len(a_s) == 1 else (a_s[0], width)
        elif gate.op == "concat_cols":
            in_shapes = [shapes[i] for i in gate.inputs]
            if not in_shapes or any(s != in_shapes[0] for s in in_shapes):
                return False
            width = int(gate.params["width"])
            if width < 2 or in_shapes[0][-1] != width or (width & (width - 1)) != 0:
                return False
            exp_orig = (
                (len(in_shapes) * width,)
                if len(in_shapes[0]) == 1
                else (in_shapes[0][0], len(in_shapes) * width)
            )
        else:
            return False

        if actual_orig != exp_orig or wire_padded_shapes[out_w] != _pad_shape_from_orig(exp_orig):
            return False
        shapes[out_w] = exp_orig

    return True


@dataclass(frozen=True)
class CircuitGate:
    """Single algebraic, layout, or lookup gate in a traced ZK computation graph."""

    gate_id: int
    op: str
    inputs: tuple[str, ...]
    output: str
    params: dict[str, Any] = dc_field(default_factory=dict)


@dataclass
class ZKCircuit:
    """Layered arithmetic + lookup circuit compiled from a JAX function."""

    input_wires: list[str]
    weight_wires: list[str]
    output_wires: list[str]
    gates: list[CircuitGate]
    quant_config: QuantConfig = dc_field(default_factory=QuantConfig)

    def circuit_digest(self) -> bytes:
        """Compute deterministic cryptographic hash of the circuit topology."""
        t = FiatShamirTranscript("zkjax-circuit-structure", field=self.quant_config.field)
        t.absorb_bytes("inputs", ",".join(self.input_wires).encode("utf-8"))
        t.absorb_bytes("weights", ",".join(self.weight_wires).encode("utf-8"))
        t.absorb_bytes("outputs", ",".join(self.output_wires).encode("utf-8"))
        for g in self.gates:
            desc = f"{g.gate_id}:{g.op}:{','.join(g.inputs)}->{g.output}:{sorted(g.params.items())}"
            t.absorb_bytes(f"gate_{g.gate_id}", desc.encode("utf-8"))
        return t._state


def select_committed_wires(circuit: ZKCircuit) -> set[str]:
    """Select wires requiring BaseFold PCS commitments.

    Transient single-consumer algebraic/indexing wires (`matmul`, `mul`, `add`, `sub`,
    `scalar_mul`, `transpose`, `reduce_sum`, `expand_col`, `squeeze_col`, `slice_cols`,
    `concat_cols`) and public `output_wires` propagate GKR claims virtually with zero PCS.
    """
    committed: set[str] = set(circuit.input_wires) | set(circuit.weight_wires)
    claim_consumers: dict[str, int] = defaultdict(int)
    for out_w in circuit.output_wires:
        claim_consumers[out_w] += 1
    for g in circuit.gates:
        for inp in g.inputs:
            claim_consumers[inp] += 1

    output_set = set(circuit.output_wires)
    for g in circuit.gates:
        w = g.output
        if g.op == "rescale":
            committed.add(w)
        elif g.op == "activation" and w not in output_set:
            committed.add(w)
        elif claim_consumers[w] > 1 and w not in output_set:
            committed.add(w)
    return committed


@dataclass(frozen=True)
class GateProof:
    """Cryptographic proof for a single gate in the GKR circuit."""

    gate_id: int
    op: str
    challenge_point: list[int | FP4]
    claimed_output_eval: int | FP4 = 0
    claimed_input_evals: dict[str, int | FP4] = dc_field(default_factory=dict)
    extra_claim_evals: list[int | FP4] = dc_field(default_factory=list)
    unused_claimed_eval: int | FP4 | None = None
    matmul_proof: MatMulSumcheckProof | None = None
    hadamard_proof: SumcheckTripleProof | None = None
    activation_proof: LogUpActivationProof | None = None
    remainder_commitment: MultilinearCommitment | None = None
    rem_range_proof: LogUpRangeProof | None = None
    y_range_proof: LogUpRangeProof | None = None
    claim_openings: list[MultilinearOpeningProof] = dc_field(default_factory=list)
    wire_openings: dict[str, MultilinearOpeningProof] = dc_field(default_factory=dict)
    deferred_logup_keys: dict[str, str] = dc_field(default_factory=dict)
    rem_eval_at_r: int | FP4 | None = None


@dataclass(frozen=True)
class GKRCircuitProof:
    """Full non-interactive GKR + Sumcheck + LogUp + BaseFold PCS proof."""

    circuit_hash: bytes
    wire_commitments: dict[str, MultilinearCommitment]
    wire_padded_shapes: dict[str, tuple[int, ...]]
    wire_orig_shapes: dict[str, tuple[int, ...]]
    gate_proofs: list[GateProof]
    public_outputs_field: dict[str, list[int]]
    leaf_wire_openings: dict[str, list[MultilinearOpeningProof]] = dc_field(
        default_factory=dict
    )
    challenge_field: str = "fp4"
    batched_pcs: bool = True
    zk_blinding: bool = False
    phase1_packed_commitments: dict[int, PackedMultilinearCommitment] = dc_field(
        default_factory=dict
    )
    phase2_packed_commitments: dict[int, PackedMultilinearCommitment] = dc_field(
        default_factory=dict
    )
    deferred_logup_proofs: dict[str, DeferredLogUpProof] = dc_field(
        default_factory=dict
    )
    batched_openings: dict[int, BatchedMultilinearOpeningProof] = dc_field(
        default_factory=dict
    )
    blowup_factor: int = 4
    pow_bits: int = 0
    private_outputs: bool = False
    private_output_evals: dict[str, int | FP4] = dc_field(default_factory=dict)


def execute_zk_circuit(
    circuit: ZKCircuit,
    wire_inputs: dict[str, jax.Array],
    interpret: bool | None = None,
) -> tuple[dict[str, jax.Array], dict[str, jax.Array]]:
    """Execute a `ZKCircuit` in F_p using Pallas kernels."""
    field = circuit.quant_config.field
    values: dict[str, jax.Array] = {
        k: field.to_field(v) for k, v in wire_inputs.items()
    }
    remainders: dict[str, jax.Array] = {}

    for gate in circuit.gates:
        if gate.op == "matmul":
            values[gate.output] = pallas_matmul_mod(
                values[gate.inputs[0]], values[gate.inputs[1]], field=field, interpret=interpret
            )
        elif gate.op == "add":
            values[gate.output] = pallas_field_add(
                values[gate.inputs[0]], values[gate.inputs[1]], field=field, interpret=interpret
            )
        elif gate.op == "sub":
            values[gate.output] = pallas_field_sub(
                values[gate.inputs[0]], values[gate.inputs[1]], field=field, interpret=interpret
            )
        elif gate.op == "mul":
            values[gate.output] = pallas_field_mul(
                values[gate.inputs[0]], values[gate.inputs[1]], field=field, interpret=interpret
            )
        elif gate.op == "scalar_mul":
            a = values[gate.inputs[0]]
            scalar = int(gate.params["scalar"]) % field.modulus
            s_arr = jnp.full_like(a, scalar)
            values[gate.output] = pallas_field_mul(a, s_arr, field=field, interpret=interpret)
        elif gate.op == "transpose":
            a = values[gate.inputs[0]]
            if a.ndim != 2:
                raise ValueError(f"transpose expects 2D tensor, got {a.shape}")
            values[gate.output] = jnp.transpose(a, (1, 0))
        elif gate.op == "expand_col":
            values[gate.output] = values[gate.inputs[0]].reshape(-1, 1)
        elif gate.op == "squeeze_col":
            values[gate.output] = values[gate.inputs[0]].reshape(-1)
        elif gate.op == "reduce_sum":
            a = values[gate.inputs[0]]
            keepdims = bool(gate.params.get("keepdims", False))
            summed = jnp.mod(jnp.sum(a, axis=-1, keepdims=keepdims), field.modulus)
            if summed.ndim == 0:
                summed = summed.reshape(1)
            values[gate.output] = summed
        elif gate.op == "slice_cols":
            a = values[gate.inputs[0]]
            start = int(gate.params["start"])
            width = int(gate.params["width"])
            values[gate.output] = a[..., start : start + width]
        elif gate.op == "concat_cols":
            values[gate.output] = jnp.concatenate(
                [values[inp] for inp in gate.inputs], axis=-1
            )
        elif gate.op == "rescale":
            y_rescaled, rem = circuit.quant_config.rescale_field(values[gate.inputs[0]])
            values[gate.output] = y_rescaled
            remainders[gate.output] = rem
        elif gate.op == "activation":
            values[gate.output] = circuit.quant_config.apply_activation_in_field(
                values[gate.inputs[0]], gate.params["kind"]
            )
        else:
            raise ValueError(f"Unsupported circuit gate op: {gate.op}")

    return values, remainders


def _comm_k_for_data_vars(data_vars: int, zk_blinding: bool, num_queries: int) -> int:
    if not zk_blinding:
        return data_vars
    return data_vars + compute_zk_mask_vars(data_vars, num_queries)


def _describe_batched_commitments(
    circuit: ZKCircuit,
    wire_padded_shapes: dict[str, tuple[int, ...]],
    wire_commitments: dict[str, MultilinearCommitment],
    zk_blinding: bool,
    num_queries: int,
    challenge_field: str,
    private_outputs: bool = False,
) -> tuple[
    dict[int, list[str]],  # phase1_keys[k_comm] -> ordered poly keys ("w:..." or "r:gid")
    dict[int, list[tuple[str, int, str, int]]],  # phase2_items[k_comm] -> [(l_key, data_vars, kind, gate_id)]
    list[tuple[str, CircuitGate, str]],  # ordered lookup descriptors [(l_key, gate, role)]
]:
    """Deterministic forward inventory of Phase-1 & Phase-2 packed polynomials."""
    ind_wire_set = set(circuit.input_wires) | set(circuit.weight_wires)
    if private_outputs:
        ind_wire_set |= set(circuit.output_wires)
    committed_all = select_committed_wires(circuit)
    interm_committed = committed_all - ind_wire_set

    p1_groups: dict[int, list[str]] = defaultdict(list)
    p2_items: dict[int, list[tuple[str, int, str, int]]] = defaultdict(list)
    lookups: list[tuple[str, CircuitGate, str]] = []

    for g in circuit.gates:
        if g.output in interm_committed:
            d_vars = int(np.prod(wire_padded_shapes[g.output])).bit_length() - 1
            k_c = _comm_k_for_data_vars(d_vars, zk_blinding, num_queries)
            p1_groups[k_c].append(f"w:{g.output}")

        if g.op == "rescale":
            d_vars = int(np.prod(wire_padded_shapes[g.output])).bit_length() - 1
            k_c = _comm_k_for_data_vars(d_vars, zk_blinding, num_queries)
            p1_groups[k_c].append(f"r:{g.gate_id}")

            lk_rem = f"rem_range:{g.gate_id}"
            lk_y = f"y_range:{g.gate_id}"
            p2_items[k_c].append((lk_rem, d_vars, "rem_range", g.gate_id))
            p2_items[k_c].append((lk_y, d_vars, "y_range", g.gate_id))
            lookups.append((lk_rem, g, "rem_range"))
            lookups.append((lk_y, g, "y_range"))

        elif g.op == "activation":
            d_vars = int(np.prod(wire_padded_shapes[g.output])).bit_length() - 1
            k_c = _comm_k_for_data_vars(d_vars, zk_blinding, num_queries)
            lk_act = f"act:{g.gate_id}"
            p2_items[k_c].append((lk_act, d_vars, g.params["kind"], g.gate_id))
            lookups.append((lk_act, g, "act"))

    # Note: Phase 4 uses wire_commitments[w] sorted by wire name, followed by p1, followed by p2
    del wire_commitments, challenge_field
    return p1_groups, p2_items, lookups


def _build_slice_concat_prefix_bits(
    idx: int, num_bits: int, ext_field: QuarticExtensionField | None
) -> list[int | FP4]:
    zero = _e_zero(ext_field)
    one = _e_one(ext_field)
    return [one if ((idx >> (num_bits - 1 - b)) & 1) else zero for b in range(num_bits)]


def _propagate_slice_cols(
    gate: CircuitGate,
    r_out: Sequence[int | FP4],
    v_out: int | FP4,
    pad_a: tuple[int, ...],
    ext_field: QuarticExtensionField | None,
) -> tuple[list[int | FP4], int | FP4]:
    """Zero-sumcheck coordinate injection for `slice_cols` (`width >= 2`)."""
    start = int(gate.params["start"])
    width = int(gate.params["width"])
    if width < 2:
        raise ValueError("Zero-sumcheck slice_cols requires width >= 2.")
    n_pad_a = pad_a[-1]
    v_n_a = n_pad_a.bit_length() - 1
    v_w = width.bit_length() - 1
    v_h = v_n_a - v_w
    block_idx = start // width
    prefix = _build_slice_concat_prefix_bits(block_idx, v_h, ext_field)
    if len(pad_a) == 2:
        v_m = pad_a[0].bit_length() - 1
        return list(r_out[:v_m]) + prefix + list(r_out[v_m:]), v_out
    return prefix + list(r_out), v_out


def _eq_bits_at_point(
    idx: int,
    r_h: Sequence[int | FP4],
    field: PrimeField,
    ext_field: QuarticExtensionField | None,
) -> int | FP4:
    """Evaluate `eq(bits(idx), r_h)` over F_p or F_{p^4}."""
    num_bits = len(r_h)
    one = _e_one(ext_field)
    acc = one
    for b in range(num_bits):
        bit = (idx >> (num_bits - 1 - b)) & 1
        rb = r_h[b]
        term = rb if bit else _e_sub(one, rb, field, ext_field)
        acc = _e_mul(acc, term, field, ext_field)
    return acc


def prove_gkr_circuit(
    circuit: ZKCircuit,
    wire_inputs: dict[str, jax.Array],
    precommitted_states: dict[str, CommittedTensorState] | None = None,
    num_queries: int = 4,
    interpret: bool | None = None,
    zk_seed: int | None = None,
    salt_inputs: bool = False,
    challenge_field: str = "fp4",
    batched_pcs: bool = True,
    zk_blinding: bool = False,
    blowup_factor: int = 4,
    pow_bits: int = 0,
    private_outputs: bool = False,
) -> tuple[dict[str, jax.Array], GKRCircuitProof]:
    """Execute `circuit` via Pallas and generate a GKR + Sumcheck + LogUp + BaseFold proof."""
    wire_values, proof, _ = prove_gkr_circuit_with_states(
        circuit=circuit,
        wire_inputs=wire_inputs,
        precommitted_states=precommitted_states,
        num_queries=num_queries,
        interpret=interpret,
        zk_seed=zk_seed,
        salt_inputs=salt_inputs,
        challenge_field=challenge_field,
        batched_pcs=batched_pcs,
        zk_blinding=zk_blinding,
        blowup_factor=blowup_factor,
        pow_bits=pow_bits,
        private_outputs=private_outputs,
    )
    return wire_values, proof


def prove_gkr_circuit_with_states(
    circuit: ZKCircuit,
    wire_inputs: dict[str, jax.Array],
    precommitted_states: dict[str, CommittedTensorState] | None = None,
    num_queries: int = 4,
    interpret: bool | None = None,
    zk_seed: int | None = None,
    salt_inputs: bool = False,
    challenge_field: str = "fp4",
    batched_pcs: bool = True,
    zk_blinding: bool = False,
    blowup_factor: int = 4,
    pow_bits: int = 0,
    private_outputs: bool = False,
) -> tuple[dict[str, jax.Array], GKRCircuitProof, dict[str, CommittedTensorState]]:
    """Execute `circuit` and return `(wire_values, proof, output_states)` for streaming chaining."""
    if challenge_field not in ("fp", "fp4"):
        raise ValueError(f"Unsupported challenge_field={challenge_field!r}")
    eff_seed = zk_seed
    if (zk_blinding or private_outputs) and eff_seed is None:
        eff_seed = secrets.randbits(62) | 1
    field = circuit.quant_config.field
    ext_field = QuarticExtensionField(field) if challenge_field == "fp4" else None

    if batched_pcs:
        return _prove_gkr_batched(
            circuit=circuit,
            wire_inputs=wire_inputs,
            precommitted_states=precommitted_states,
            num_queries=num_queries,
            interpret=interpret,
            zk_seed=eff_seed,
            salt_inputs=salt_inputs,
            challenge_field=challenge_field,
            zk_blinding=zk_blinding,
            field=field,
            ext_field=ext_field,
            blowup_factor=blowup_factor,
            pow_bits=pow_bits,
            private_outputs=private_outputs,
        )

    if private_outputs or blowup_factor != 4 or pow_bits != 0:
        raise ValueError(
            "Custom blowup_factor, pow_bits, and private_outputs require batched_pcs=True."
        )
    wire_values, proof = _prove_gkr_unbatched(
        circuit=circuit,
        wire_inputs=wire_inputs,
        precommitted_states=precommitted_states,
        num_queries=num_queries,
        interpret=interpret,
        zk_seed=eff_seed,
        salt_inputs=salt_inputs,
        challenge_field=challenge_field,
        zk_blinding=zk_blinding,
        field=field,
        ext_field=ext_field,
    )
    return wire_values, proof, {}


def _prove_gkr_batched(
    circuit: ZKCircuit,
    wire_inputs: dict[str, jax.Array],
    precommitted_states: dict[str, CommittedTensorState] | None,
    num_queries: int,
    interpret: bool | None,
    zk_seed: int | None,
    salt_inputs: bool,
    challenge_field: str,
    zk_blinding: bool,
    field: PrimeField,
    ext_field: QuarticExtensionField | None,
    blowup_factor: int = 4,
    pow_bits: int = 0,
    private_outputs: bool = False,
) -> tuple[dict[str, jax.Array], GKRCircuitProof, dict[str, CommittedTensorState]]:
    wire_values, remainders = execute_zk_circuit(circuit, wire_inputs, interpret=interpret)

    padded_tables: dict[str, jax.Array] = {}
    wire_orig_shapes: dict[str, tuple[int, ...]] = {}
    wire_padded_shapes: dict[str, tuple[int, ...]] = {}
    for name, val in wire_values.items():
        padded_flat, orig_s, pad_s = pad_tensor_for_mle(val, field=field)
        padded_tables[name] = padded_flat
        wire_orig_shapes[name] = orig_s
        wire_padded_shapes[name] = pad_s

    rem_padded: dict[int, jax.Array] = {}
    for g in circuit.gates:
        if g.op == "rescale":
            rf, _, _ = pad_tensor_for_mle(remainders[g.output], field=field)
            rem_padded[g.gate_id] = rf

    # Commit input_wires, weight_wires, and (when private_outputs=True) output_wires individually
    ind_states: dict[str, CommittedTensorState] = {}
    wire_commitments: dict[str, MultilinearCommitment] = {}
    input_set = set(circuit.input_wires)
    output_set = set(circuit.output_wires)
    ind_wire_names = set(circuit.input_wires) | set(circuit.weight_wires)
    if private_outputs:
        ind_wire_names |= output_set
    for idx, name in enumerate(sorted(ind_wire_names)):
        if precommitted_states and name in precommitted_states:
            st = precommitted_states[name]
            if st.commitment.fri_commitment.blowup_factor != blowup_factor:
                raise ValueError(
                    f"Precommitted state {name!r} has blowup_factor={st.commitment.fri_commitment.blowup_factor}, "
                    f"expected {blowup_factor}."
                )
        else:
            is_in = name in input_set
            use_salt = salt_inputs if is_in else True
            use_blind = zk_blinding and (salt_inputs if is_in else True)
            use_seed = (
                _derive_child_seed(zk_seed, f"inw_{name}", idx)
                if (use_salt or use_blind)
                else None
            )
            st = commit_multilinear(
                padded_tables[name],
                blowup_factor=blowup_factor,
                field=field,
                interpret=interpret,
                zk_seed=use_seed,
                zk_blinding=use_blind,
                num_queries=num_queries,
            )
        ind_states[name] = st
        wire_commitments[name] = st.commitment

    p1_groups, p2_items, lookups = _describe_batched_commitments(
        circuit,
        wire_padded_shapes,
        wire_commitments,
        zk_blinding,
        num_queries,
        challenge_field,
        private_outputs=private_outputs,
    )

    # Phase 1: Pack & commit intermediate wires and rescale remainders by `k_comm`
    p1_states: dict[int, PackedCommittedState] = {}
    p1_commitments: dict[int, PackedMultilinearCommitment] = {}
    p1_poly_loc: dict[str, tuple[int, int]] = {}  # poly_key -> (k_comm, col_idx)
    for k_comm in sorted(p1_groups.keys()):
        keys = p1_groups[k_comm]
        tbls: list[jax.Array] = []
        for col_idx, pk in enumerate(keys):
            p1_poly_loc[pk] = (k_comm, col_idx)
            if pk.startswith("w:"):
                tbls.append(padded_tables[pk[2:]])
            else:
                gid = int(pk.split(":")[1])
                tbls.append(rem_padded[gid])
        st_p1 = commit_multilinear_packed(
            tbls,
            blowup_factor=blowup_factor,
            field=field,
            interpret=interpret,
            zk_seed=_derive_child_seed(zk_seed, "phase1_pack", k_comm),
            zk_blinding=zk_blinding,
            num_queries=num_queries,
            target_num_vars=k_comm,
        )
        p1_states[k_comm] = st_p1
        p1_commitments[k_comm] = st_p1.commitment

    # Start Transcript v3
    transcript = FiatShamirTranscript("zkjax-gkr-proof-v3", field=field)
    c_hash = circuit.circuit_digest()
    transcript.absorb_bytes("circuit_hash", c_hash)
    transcript.absorb_ints(
        "mode_meta",
        [1 if challenge_field == "fp4" else 0, 1, 1 if zk_blinding else 0],
    )
    if blowup_factor != 4 or pow_bits != 0 or private_outputs:
        transcript.absorb_ints(
            "gkr_v04_cfg",
            [blowup_factor, pow_bits, 1 if private_outputs else 0],
        )
    for name in sorted(wire_commitments.keys()):
        wc = wire_commitments[name]
        transcript.absorb_bytes("ind_name", name.encode("utf-8"))
        transcript.absorb_ints("ind_root", wc.fri_commitment.lde_root)
        transcript.absorb_ints("ind_vars", [wc.num_vars, wc.num_mask_vars])

    for k_comm in sorted(p1_commitments.keys()):
        p1c = p1_commitments[k_comm]
        transcript.absorb_ints("p1_k", [k_comm, p1c.num_polys, p1c.num_mask_vars])
        transcript.absorb_ints("p1_root", p1c.lde_root)

    public_outputs_field: dict[str, list[int]] = {}
    if not private_outputs:
        for out_w in circuit.output_wires:
            flat_out = [int(x) for x in np.asarray(wire_values[out_w]).reshape(-1)]
            public_outputs_field[out_w] = flat_out
            transcript.absorb_ints(f"pub_out_{out_w}", flat_out)

    # Phase 2: Prepare all sparse LogUp multiplicities, absorb -> shared (beta, gamma) -> commit h
    qcfg = circuit.quant_config
    rem_low, rem_high = qcfg.remainder_bounds

    prepared_meta: dict[str, dict[str, Any]] = {}
    for l_key, gate, role in lookups:
        if role == "rem_range":
            v_pad = rem_padded[gate.gate_id]
            n_pad = v_pad.shape[0]
            mults = compute_sparse_range_multiplicities(v_pad, rem_low, rem_high, field)
            low, high, kind_tag = rem_low, rem_high, "__range__"
            x_pad_lu = v_pad
            y_pad_lu = None
        elif role == "y_range":
            v_pad = padded_tables[gate.output]
            n_pad = v_pad.shape[0]
            mults = compute_sparse_range_multiplicities(v_pad, qcfg.min_int, qcfg.max_int, field)
            low, high, kind_tag = qcfg.min_int, qcfg.max_int, "__range__"
            x_pad_lu = v_pad
            y_pad_lu = None
        else:
            in_x = gate.inputs[0]
            kind_tag = gate.params["kind"]
            low, high = 0, 0
            _, t_out = qcfg.build_activation_table(kind_tag)
            act_zero = int(t_out[0 - qcfg.min_int]) % field.modulus
            valid_mask = _build_valid_mask_table(
                wire_orig_shapes[gate.output], wire_padded_shapes[gate.output]
            )
            x_pad_lu = padded_tables[in_x]
            y_pad_lu = field.add(
                padded_tables[gate.output],
                field.mul((1 - valid_mask) % field.modulus, act_zero),
            )
            n_pad = x_pad_lu.shape[0]
            mults = compute_sparse_act_multiplicities(x_pad_lu, qcfg)

        flat_m = [x for pair in mults for x in pair]
        transcript.absorb_bytes("p2_lkey", l_key.encode("utf-8"))
        transcript.absorb_ints("p2_meta", [n_pad, low, high])
        transcript.absorb_ints("p2_mult", flat_m)
        prepared_meta[l_key] = {
            "kind": kind_tag,
            "n_pad": n_pad,
            "low": low,
            "high": high,
            "mults": mults,
            "x_pad": x_pad_lu,
            "y_pad": y_pad_lu,
        }

    if ext_field is None:
        lu_beta: int | FP4 = transcript.squeeze_challenge("p2_beta")
        lu_gamma: int | FP4 = transcript.squeeze_challenge("p2_gamma")
    else:
        lu_beta = transcript.squeeze_challenge_fp4("p2_beta")
        lu_gamma = transcript.squeeze_challenge_fp4("p2_gamma")

    p2_cols_by_k: dict[int, list[jax.Array]] = defaultdict(list)
    p2_poly_loc: dict[str, tuple[int, list[int]]] = {}  # l_key -> (k_comm, [col_indices])
    num_h_cols = 1 if ext_field is None else 4

    for l_key, gate, role in lookups:
        info = prepared_meta[l_key]
        n_pad = info["n_pad"]
        d_vars = n_pad.bit_length() - 1
        k_comm = _comm_k_for_data_vars(d_vars, zk_blinding, num_queries)

        if info["kind"] == "__range__":
            sg = (
                _avoid_range_collision_fp(int(lu_gamma), info["low"], info["high"], field.modulus)
                if ext_field is None
                else _avoid_range_collision_fp4(lu_gamma, info["low"], info["high"], field)  # type: ignore[arg-type]
            )
            h_arr, denom_arr, w_sum = compute_logup_range_reciprocals(
                info["x_pad"], sg, field, ext_field
            )
        else:
            t_in, t_out = qcfg.build_activation_table(info["kind"])
            sg = resolve_act_gamma(
                info["mults"],
                np.asarray(t_in, dtype=np.int64),
                np.asarray(t_out, dtype=np.int64),
                lu_beta,
                lu_gamma,
                field,
                ext_field,
            )
            h_arr, denom_arr, w_sum = compute_logup_act_reciprocals(
                info["x_pad"], info["y_pad"], lu_beta, sg, field, ext_field
            )

        h_cols = [h_arr] if ext_field is None else [h_arr[:, c] for c in range(4)]
        start_col = len(p2_cols_by_k[k_comm])
        p2_cols_by_k[k_comm].extend(h_cols)
        p2_poly_loc[l_key] = (k_comm, list(range(start_col, start_col + num_h_cols)))
        info["safe_gamma"] = sg
        info["h_array"] = h_arr
        info["h_cols"] = h_cols
        info["denom_array"] = denom_arr
        info["witness_sum"] = w_sum

    p2_states: dict[int, PackedCommittedState] = {}
    p2_commitments: dict[int, PackedMultilinearCommitment] = {}
    for k_comm in sorted(p2_cols_by_k.keys()):
        st_p2 = commit_multilinear_packed(
            p2_cols_by_k[k_comm],
            blowup_factor=blowup_factor,
            field=field,
            interpret=interpret,
            zk_seed=_derive_child_seed(zk_seed, "phase2_pack", k_comm),
            zk_blinding=zk_blinding,
            num_queries=num_queries,
            target_num_vars=k_comm,
        )
        p2_states[k_comm] = st_p2
        p2_commitments[k_comm] = st_p2.commitment
        transcript.absorb_ints("p2_k", [k_comm, st_p2.commitment.num_polys, st_p2.commitment.num_mask_vars])
        transcript.absorb_ints("p2_root", st_p2.commitment.lde_root)

    for l_key, _, _ in lookups:
        _e_absorb(transcript, f"p2_wsum_{l_key}", [prepared_meta[l_key]["witness_sum"]], ext_field)

    # Phase 3: GKR Backward Pass over E (collecting deferred claims per k_comm)
    # Claim record inside bucket k_comm: ("ind"|"p1"|"p2", poly_identifier, data_point, eval_val)
    deferred_claims_by_k: dict[int, list[tuple[str, Any, list[int | FP4], int | FP4]]] = defaultdict(list)

    def add_ind_claim(w_name: str, pt: Sequence[int | FP4], val: int | FP4) -> None:
        k_c = ind_states[w_name].commitment.num_vars
        deferred_claims_by_k[k_c].append(("ind", w_name, _norm_pt(pt, field, ext_field), _norm_elem(val, field, ext_field)))

    def add_p1_claim(pk: str, pt: Sequence[int | FP4], val: int | FP4) -> None:
        k_c, c_idx = p1_poly_loc[pk]
        deferred_claims_by_k[k_c].append(("p1", c_idx, _norm_pt(pt, field, ext_field), _norm_elem(val, field, ext_field)))

    def add_p2_h_claims(l_key: str, dlp: DeferredLogUpProof) -> None:
        k_c, c_indices = p2_poly_loc[l_key]
        inv2_e = _e_embed(pow(2, field.modulus - 2, field.modulus), field, ext_field)
        half_pt = [inv2_e for _ in dlp.sc_point]
        for ci, ev_sc in zip(c_indices, dlp.h_col_evals_at_sc):
            deferred_claims_by_k[k_c].append(("p2", ci, _norm_pt(dlp.sc_point, field, ext_field), _norm_elem(ev_sc, field, ext_field)))
        for ci, ev_h in zip(c_indices, dlp.h_col_evals_at_half):
            deferred_claims_by_k[k_c].append(("p2", ci, half_pt, _norm_elem(ev_h, field, ext_field)))

    claims: dict[str, list[tuple[list[int | FP4], int | FP4]]] = defaultdict(list)
    private_output_evals: dict[str, int | FP4] = {}
    for out_w in circuit.output_wires:
        num_vars_out = int(np.prod(wire_padded_shapes[out_w])).bit_length() - 1
        r_init = _e_squeeze(transcript, num_vars_out, f"init_out_chal_{out_w}", ext_field)
        v_init = _e_eval_base_mle(padded_tables[out_w], r_init, field, ext_field, interpret)
        if private_outputs:
            v_norm = _norm_elem(v_init, field, ext_field)
            private_output_evals[out_w] = v_norm
            _e_absorb(transcript, f"priv_out_eval_{out_w}", [v_norm], ext_field)
            claims[out_w].append((r_init, v_norm))
        else:
            claims[out_w].append((r_init, v_init))

    gate_proofs: list[GateProof] = []
    deferred_logup_proofs: dict[str, DeferredLogUpProof] = {}

    for gate in reversed(circuit.gates):
        out_w = gate.output
        out_claims = claims.pop(out_w, [])
        num_vars_out = int(np.prod(wire_padded_shapes[out_w])).bit_length() - 1
        extra_evals: list[int | FP4] = []
        unused_eval: int | FP4 | None = None

        if out_w in output_set:
            if private_outputs:
                if len(out_claims) > 1:
                    extra_evals = [val for _, val in out_claims]
                    _e_absorb(transcript, f"priv_out_claims_{gate.gate_id}", extra_evals, ext_field)
                for pt, val in out_claims:
                    add_ind_claim(out_w, pt, val)
            r_out, v_out = out_claims[0]
        elif f"w:{out_w}" in p1_poly_loc:
            if out_claims:
                extra_evals = [val for _, val in out_claims]
                _e_absorb(transcript, f"p1_out_claims_{gate.gate_id}", extra_evals, ext_field)
                for pt, val in out_claims:
                    add_p1_claim(f"w:{out_w}", pt, val)
                r_out, v_out = out_claims[0]
            else:
                r_out = _e_squeeze(transcript, num_vars_out, f"unused_gate_{gate.gate_id}", ext_field)
                v_out = _e_eval_base_mle(padded_tables[out_w], r_out, field, ext_field, interpret)
                unused_eval = v_out
                _e_absorb(transcript, f"unused_val_{gate.gate_id}", [v_out], ext_field)
                add_p1_claim(f"w:{out_w}", r_out, v_out)
        else:
            if len(out_claims) == 1:
                r_out, v_out = out_claims[0]
            elif len(out_claims) == 0:
                r_out = _e_squeeze(transcript, num_vars_out, f"unused_gate_{gate.gate_id}", ext_field)
                v_out = _e_eval_base_mle(padded_tables[out_w], r_out, field, ext_field, interpret)
                unused_eval = v_out
                _e_absorb(transcript, f"unused_val_{gate.gate_id}", [v_out], ext_field)
            else:
                raise RuntimeError(f"Uncommitted wire {out_w} has {len(out_claims)} claims.")

        if gate.op == "matmul":
            in_a, in_b = gate.inputs[0], gate.inputs[1]
            a_is_1d = len(wire_orig_shapes[in_a]) == 1
            b_is_1d = len(wire_orig_shapes[in_b]) == 1
            a_2d = wire_values[in_a][None, :] if a_is_1d else jnp.atleast_2d(wire_values[in_a])
            b_2d = wire_values[in_b][:, None] if b_is_1d else jnp.atleast_2d(wire_values[in_b])
            m_pad = max(2, next_power_of_two(a_2d.shape[0]))
            n_pad = max(2, next_power_of_two(b_2d.shape[1]))
            v_m, v_n = m_pad.bit_length() - 1, n_pad.bit_length() - 1
            z = _e_zero(ext_field)
            if a_is_1d and not b_is_1d:
                r_i, r_j = [z], list(r_out)
            elif not a_is_1d and b_is_1d:
                r_i, r_j = list(r_out), [z]
            else:
                r_i, r_j = list(r_out[:v_m]), list(r_out[v_m : v_m + v_n])

            if ext_field is None:
                mm_proof = prove_matmul_sumcheck(
                    a_2d, b_2d, r_i=[int(x) for x in r_i], r_j=[int(x) for x in r_j],
                    transcript=transcript, field=field, interpret=interpret
                )
            else:
                mm_proof = prove_matmul_sumcheck_fp4(
                    a_2d, b_2d, r_i=r_i, r_j=r_j,  # type: ignore[arg-type]
                    transcript=transcript, ext_field=ext_field, interpret=interpret
                )
            w_pt_a = list(mm_proof.r_k) if a_is_1d else (r_i + list(mm_proof.r_k))
            w_pt_b = list(mm_proof.r_k) if b_is_1d else (list(mm_proof.r_k) + r_j)
            claims[in_a].append((w_pt_a, mm_proof.a_eval))
            claims[in_b].append((w_pt_b, mm_proof.b_eval))
            gate_proofs.append(
                GateProof(
                    gate_id=gate.gate_id, op=gate.op, challenge_point=list(r_out),
                    claimed_output_eval=v_out, extra_claim_evals=extra_evals,
                    unused_claimed_eval=unused_eval, matmul_proof=mm_proof,
                )
            )

        elif gate.op in ("add", "sub"):
            in_a, in_b = gate.inputs[0], gate.inputs[1]
            pt_a, _ = _project_broadcast_claim(wire_orig_shapes[in_a], wire_orig_shapes[out_w], wire_padded_shapes[out_w], r_out, field, ext_field)
            pt_b, _ = _project_broadcast_claim(wire_orig_shapes[in_b], wire_orig_shapes[out_w], wire_padded_shapes[out_w], r_out, field, ext_field)
            v_a = _e_eval_base_mle(padded_tables[in_a], pt_a, field, ext_field, interpret)
            v_b = _e_eval_base_mle(padded_tables[in_b], pt_b, field, ext_field, interpret)
            _e_absorb(transcript, f"gate_ab_{gate.gate_id}", [v_a, v_b], ext_field)
            claims[in_a].append((pt_a, v_a))
            claims[in_b].append((pt_b, v_b))
            gate_proofs.append(
                GateProof(
                    gate_id=gate.gate_id, op=gate.op, challenge_point=list(r_out),
                    claimed_output_eval=v_out, extra_claim_evals=extra_evals,
                    unused_claimed_eval=unused_eval, claimed_input_evals={"lhs": v_a, "rhs": v_b},
                )
            )

        elif gate.op == "scalar_mul":
            in_a = gate.inputs[0]
            v_a = _e_eval_base_mle(padded_tables[in_a], r_out, field, ext_field, interpret)
            _e_absorb(transcript, f"gate_scmul_{gate.gate_id}", [v_a], ext_field)
            claims[in_a].append((list(r_out), v_a))
            gate_proofs.append(
                GateProof(
                    gate_id=gate.gate_id, op=gate.op, challenge_point=list(r_out),
                    claimed_output_eval=v_out, extra_claim_evals=extra_evals,
                    unused_claimed_eval=unused_eval, claimed_input_evals={"lhs": v_a},
                )
            )

        elif gate.op == "transpose":
            in_a = gate.inputs[0]
            m_pad_a, n_pad_a = wire_padded_shapes[in_a]
            v_n, v_m = n_pad_a.bit_length() - 1, m_pad_a.bit_length() - 1
            pt_a = list(r_out[v_n : v_n + v_m]) + list(r_out[:v_n])
            claims[in_a].append((pt_a, v_out))
            gate_proofs.append(
                GateProof(
                    gate_id=gate.gate_id, op=gate.op, challenge_point=list(r_out),
                    claimed_output_eval=v_out, extra_claim_evals=extra_evals,
                    unused_claimed_eval=unused_eval,
                )
            )

        elif gate.op == "expand_col":
            in_a = gate.inputs[0]
            pt_a = list(r_out[:-1])
            v_a = _e_eval_base_mle(padded_tables[in_a], pt_a, field, ext_field, interpret)
            _e_absorb(transcript, f"gate_expcol_{gate.gate_id}", [v_a], ext_field)
            claims[in_a].append((pt_a, v_a))
            gate_proofs.append(
                GateProof(
                    gate_id=gate.gate_id, op=gate.op, challenge_point=list(r_out),
                    claimed_output_eval=v_out, extra_claim_evals=extra_evals,
                    unused_claimed_eval=unused_eval, claimed_input_evals={"lhs": v_a},
                )
            )

        elif gate.op == "squeeze_col":
            in_a = gate.inputs[0]
            claims[in_a].append((list(r_out) + [_e_zero(ext_field)], v_out))
            gate_proofs.append(
                GateProof(
                    gate_id=gate.gate_id, op=gate.op, challenge_point=list(r_out),
                    claimed_output_eval=v_out, extra_claim_evals=extra_evals,
                    unused_claimed_eval=unused_eval,
                )
            )

        elif gate.op == "slice_cols":
            in_a = gate.inputs[0]
            pt_a, v_in = _propagate_slice_cols(gate, r_out, v_out, wire_padded_shapes[in_a], ext_field)
            claims[in_a].append((pt_a, v_in))
            gate_proofs.append(
                GateProof(
                    gate_id=gate.gate_id, op=gate.op, challenge_point=list(r_out),
                    claimed_output_eval=v_out, extra_claim_evals=extra_evals,
                    unused_claimed_eval=unused_eval,
                )
            )

        elif gate.op == "concat_cols":
            width = int(gate.params["width"])
            v_w = width.bit_length() - 1
            h_pad = max(2, next_power_of_two(len(gate.inputs)))
            v_h = h_pad.bit_length() - 1
            pad_out = wire_padded_shapes[out_w]
            if len(pad_out) == 2:
                v_m = pad_out[0].bit_length() - 1
                pt_in = list(r_out[:v_m]) + list(r_out[v_m + v_h :])
            else:
                pt_in = list(r_out[v_h:])
            in_evals: dict[str, int | FP4] = {}
            in_eval_list: list[int | FP4] = []
            for h_idx, inp_w in enumerate(gate.inputs):
                ev_h = _e_eval_base_mle(padded_tables[inp_w], pt_in, field, ext_field, interpret)
                in_evals[f"c_{h_idx}"] = ev_h
                in_eval_list.append(ev_h)
                claims[inp_w].append((pt_in, ev_h))
            _e_absorb(transcript, f"gate_concat_{gate.gate_id}", in_eval_list, ext_field)
            gate_proofs.append(
                GateProof(
                    gate_id=gate.gate_id, op=gate.op, challenge_point=list(r_out),
                    claimed_output_eval=v_out, extra_claim_evals=extra_evals,
                    unused_claimed_eval=unused_eval, claimed_input_evals=in_evals,
                )
            )

        elif gate.op == "reduce_sum":
            in_a = gate.inputs[0]
            pad_a = wire_padded_shapes[in_a]
            inv_2_e = _e_embed(pow(2, field.modulus - 2, field.modulus), field, ext_field)
            if len(pad_a) == 2:
                m_pad_a, n_pad_a = pad_a
                v_m = m_pad_a.bit_length() - 1
                v_n = n_pad_a.bit_length() - 1
                r_i = list(r_out) if len(wire_padded_shapes[out_w]) == 1 else list(r_out[:v_m])
                pt_a = r_i + [inv_2_e] * v_n
            else:
                v_n = pad_a[0].bit_length() - 1
                pt_a = [inv_2_e] * v_n
            v_a = _e_eval_base_mle(padded_tables[in_a], pt_a, field, ext_field, interpret)
            _e_absorb(transcript, f"gate_redsum_{gate.gate_id}", [v_a], ext_field)
            claims[in_a].append((pt_a, v_a))
            gate_proofs.append(
                GateProof(
                    gate_id=gate.gate_id, op=gate.op, challenge_point=list(r_out),
                    claimed_output_eval=v_out, extra_claim_evals=extra_evals,
                    unused_claimed_eval=unused_eval, claimed_input_evals={"lhs": v_a},
                )
            )

        elif gate.op == "mul":
            in_a, in_b = gate.inputs[0], gate.inputs[1]
            out_orig_s = wire_orig_shapes[out_w]
            a_bcast = jnp.broadcast_to(wire_values[in_a], out_orig_s)
            b_bcast = jnp.broadcast_to(wire_values[in_b], out_orig_s)
            a_exp_flat, _, _ = pad_tensor_for_mle(a_bcast, field=field)
            b_exp_flat, _, _ = pad_tensor_for_mle(b_bcast, field=field)
            if ext_field is None:
                eq_r = build_eq_table([int(c) for c in r_out], field=field)
                had_proof = prove_sumcheck_triple(
                    eq_r, a_exp_flat, b_exp_flat, transcript=transcript, field=field, interpret=interpret
                )
            else:
                eq_r4 = build_eq_table_fp4(r_out, ext_field=ext_field)  # type: ignore[arg-type]
                had_proof = prove_sumcheck_triple_fp4(
                    eq_r4, a_exp_flat, b_exp_flat, transcript=transcript, ext_field=ext_field, interpret=interpret
                )
            sc_pt = had_proof.challenges
            pt_a, _ = _project_broadcast_claim(wire_orig_shapes[in_a], out_orig_s, wire_padded_shapes[out_w], sc_pt, field, ext_field)
            pt_b, _ = _project_broadcast_claim(wire_orig_shapes[in_b], out_orig_s, wire_padded_shapes[out_w], sc_pt, field, ext_field)
            v_a = _e_eval_base_mle(padded_tables[in_a], pt_a, field, ext_field, interpret)
            v_b = _e_eval_base_mle(padded_tables[in_b], pt_b, field, ext_field, interpret)
            _e_absorb(transcript, f"gate_mul_ab_{gate.gate_id}", [v_a, v_b], ext_field)
            claims[in_a].append((pt_a, v_a))
            claims[in_b].append((pt_b, v_b))
            gate_proofs.append(
                GateProof(
                    gate_id=gate.gate_id, op=gate.op, challenge_point=list(r_out),
                    claimed_output_eval=v_out, extra_claim_evals=extra_evals,
                    unused_claimed_eval=unused_eval, claimed_input_evals={"lhs": v_a, "rhs": v_b},
                    hadamard_proof=had_proof,
                )
            )

        elif gate.op == "rescale":
            in_x = gate.inputs[0]
            lk_rem = f"rem_range:{gate.gate_id}"
            lk_y = f"y_range:{gate.gate_id}"
            m_rem = prepared_meta[lk_rem]
            dlp_rem = prove_deferred_logup_sumcheck(
                kind="__range__",
                padded_size=m_rem["n_pad"],
                nonzero_mults=m_rem["mults"],
                witness_sum=m_rem["witness_sum"],
                h_array=m_rem["h_array"],
                h_cols=m_rem["h_cols"],
                denom_array=m_rem["denom_array"],
                val_eval_fn=lambda pt, arr=m_rem["x_pad"]: [
                    _e_eval_base_mle(arr, pt, field, ext_field, interpret)
                ],
                transcript=transcript,
                field=field,
                ext_field=ext_field,
                interpret=interpret,
                low=m_rem["low"],
                high=m_rem["high"],
                label_prefix=f"rem_lu_{gate.gate_id}",
            )
            deferred_logup_proofs[lk_rem] = dlp_rem
            add_p1_claim(f"r:{gate.gate_id}", dlp_rem.sc_point, dlp_rem.val_evals_at_sc[0])
            add_p2_h_claims(lk_rem, dlp_rem)

            m_y = prepared_meta[lk_y]
            dlp_y = prove_deferred_logup_sumcheck(
                kind="__range__",
                padded_size=m_y["n_pad"],
                nonzero_mults=m_y["mults"],
                witness_sum=m_y["witness_sum"],
                h_array=m_y["h_array"],
                h_cols=m_y["h_cols"],
                denom_array=m_y["denom_array"],
                val_eval_fn=lambda pt, arr=m_y["x_pad"]: [
                    _e_eval_base_mle(arr, pt, field, ext_field, interpret)
                ],
                transcript=transcript,
                field=field,
                ext_field=ext_field,
                interpret=interpret,
                low=m_y["low"],
                high=m_y["high"],
                label_prefix=f"y_lu_{gate.gate_id}",
            )
            deferred_logup_proofs[lk_y] = dlp_y
            if out_w in output_set and private_outputs:
                add_ind_claim(out_w, dlp_y.sc_point, dlp_y.val_evals_at_sc[0])
            else:
                add_p1_claim(f"w:{out_w}", dlp_y.sc_point, dlp_y.val_evals_at_sc[0])
            add_p2_h_claims(lk_y, dlp_y)

            rem_at_r = _e_eval_base_mle(rem_padded[gate.gate_id], r_out, field, ext_field, interpret)
            _e_absorb(transcript, f"rescale_rem_r_{gate.gate_id}", [rem_at_r], ext_field)
            add_p1_claim(f"r:{gate.gate_id}", r_out, rem_at_r)

            scale_e = _e_embed(qcfg.scale, field, ext_field)
            v_x_raw = _e_add(_e_mul(scale_e, v_out, field, ext_field), rem_at_r, field, ext_field)
            claims[in_x].append((list(r_out), v_x_raw))
            gate_proofs.append(
                GateProof(
                    gate_id=gate.gate_id, op=gate.op, challenge_point=list(r_out),
                    claimed_output_eval=v_out, extra_claim_evals=extra_evals,
                    unused_claimed_eval=unused_eval,
                    deferred_logup_keys={"rem_range": lk_rem, "y_range": lk_y},
                    rem_eval_at_r=rem_at_r,
                )
            )

        elif gate.op == "activation":
            in_x = gate.inputs[0]
            lk_act = f"act:{gate.gate_id}"
            m_act = prepared_meta[lk_act]
            dlp_act = prove_deferred_logup_sumcheck(
                kind=m_act["kind"],
                padded_size=m_act["n_pad"],
                nonzero_mults=m_act["mults"],
                witness_sum=m_act["witness_sum"],
                h_array=m_act["h_array"],
                h_cols=m_act["h_cols"],
                denom_array=m_act["denom_array"],
                val_eval_fn=lambda pt, ax=m_act["x_pad"], ay=m_act["y_pad"]: [
                    _e_eval_base_mle(ax, pt, field, ext_field, interpret),
                    _e_eval_base_mle(ay, pt, field, ext_field, interpret),
                ],
                transcript=transcript,
                field=field,
                ext_field=ext_field,
                interpret=interpret,
                label_prefix=f"act_lu_{gate.gate_id}",
            )
            deferred_logup_proofs[lk_act] = dlp_act
            add_p2_h_claims(lk_act, dlp_act)

            x_eval_sc, y_lookup_sc = dlp_act.val_evals_at_sc[0], dlp_act.val_evals_at_sc[1]
            if (out_w not in output_set) or private_outputs:
                _, t_out = qcfg.build_activation_table(m_act["kind"])
                act_zero = _e_embed(int(t_out[0 - qcfg.min_int]) % field.modulus, field, ext_field)
                valid_mask_ev = _eval_valid_mask_mle(
                    wire_orig_shapes[out_w], wire_padded_shapes[out_w], dlp_act.sc_point, field, ext_field
                )
                one_minus_m = _e_sub(_e_one(ext_field), valid_mask_ev, field, ext_field)
                pad_corr = _e_mul(one_minus_m, act_zero, field, ext_field)
                y_table_ev = _e_sub(y_lookup_sc, pad_corr, field, ext_field)
                if out_w in output_set and private_outputs:
                    add_ind_claim(out_w, dlp_act.sc_point, y_table_ev)
                else:
                    add_p1_claim(f"w:{out_w}", dlp_act.sc_point, y_table_ev)

            claims[in_x].append((dlp_act.sc_point, x_eval_sc))
            gate_proofs.append(
                GateProof(
                    gate_id=gate.gate_id, op=gate.op, challenge_point=list(r_out),
                    claimed_output_eval=v_out, extra_claim_evals=extra_evals,
                    unused_claimed_eval=unused_eval,
                    deferred_logup_keys={"act": lk_act},
                )
            )

    # Leaf claims on input_wires and weight_wires
    for w_name in sorted(claims.keys()):
        st = ind_states[w_name]
        k_c = st.commitment.num_vars
        for pt, val in claims[w_name]:
            deferred_claims_by_k[k_c].append(
                ("ind", w_name, _norm_pt(pt, field, ext_field), _norm_elem(val, field, ext_field))
            )

    # Phase 4: One Batched Interleaved BaseFold opening per `k_comm` bucket
    batched_openings: dict[int, BatchedMultilinearOpeningProof] = {}
    for k_comm in sorted(deferred_claims_by_k.keys()):
        bucket = deferred_claims_by_k[k_comm]
        poly_entries: list[tuple[CommittedTensorState | PackedCommittedState, int, int]] = []
        key_to_u: dict[tuple[str, Any], int] = {}

        # Register in canonical deterministic order: sorted ind keys, then p1 cols, then p2 cols
        for kind, pid, _, _ in bucket:
            if (kind, pid) in key_to_u:
                continue
            if kind == "ind":
                st_ind = ind_states[pid]
                key_to_u[(kind, pid)] = len(poly_entries)
                poly_entries.append((st_ind, 0, st_ind.commitment.num_mask_vars))
        for kind, pid, _, _ in bucket:
            if (kind, pid) in key_to_u:
                continue
            if kind == "p1":
                st_p1 = p1_states[k_comm]
                key_to_u[(kind, pid)] = len(poly_entries)
                pk = p1_groups[k_comm][pid]
                d_vars = (
                    int(np.prod(wire_padded_shapes[pk[2:]])).bit_length() - 1
                    if pk.startswith("w:")
                    else int(np.prod(wire_padded_shapes[circuit.gates[int(pk.split(":")[1])].output])).bit_length() - 1
                )
                poly_entries.append((st_p1, pid, k_comm - d_vars))
        for kind, pid, _, _ in bucket:
            if (kind, pid) in key_to_u:
                continue
            if kind == "p2":
                st_p2 = p2_states[k_comm]
                key_to_u[(kind, pid)] = len(poly_entries)
                first_pt_len = next(len(pt) for kk, pp, pt, _ in bucket if kk == kind and pp == pid)
                poly_entries.append((st_p2, pid, k_comm - first_pt_len))

        batch_claims = [
            (key_to_u[(kind, pid)], pt, val) for kind, pid, pt, val in bucket
        ]
        batched_openings[k_comm] = open_multilinear_batch(
            poly_entries=poly_entries,
            claims=batch_claims,
            transcript=transcript,
            num_queries=num_queries,
            field=field,
            ext_field=ext_field,
            interpret=interpret,
            zk_seed=_derive_child_seed(zk_seed, "phase4_batch", k_comm),
            pow_bits=pow_bits,
        )

    proof = GKRCircuitProof(
        circuit_hash=c_hash,
        wire_commitments=wire_commitments,
        wire_padded_shapes=wire_padded_shapes,
        wire_orig_shapes=wire_orig_shapes,
        gate_proofs=gate_proofs,
        public_outputs_field=public_outputs_field,
        challenge_field=challenge_field,
        batched_pcs=True,
        zk_blinding=zk_blinding,
        phase1_packed_commitments=p1_commitments,
        phase2_packed_commitments=p2_commitments,
        deferred_logup_proofs=deferred_logup_proofs,
        batched_openings=batched_openings,
        blowup_factor=blowup_factor,
        pow_bits=pow_bits,
        private_outputs=private_outputs,
        private_output_evals=private_output_evals,
    )
    output_states = {out_w: ind_states[out_w] for out_w in circuit.output_wires} if private_outputs else {}
    return wire_values, proof, output_states


def _prove_gkr_unbatched(
    circuit: ZKCircuit,
    wire_inputs: dict[str, jax.Array],
    precommitted_states: dict[str, CommittedTensorState] | None,
    num_queries: int,
    interpret: bool | None,
    zk_seed: int | None,
    salt_inputs: bool,
    challenge_field: str,
    zk_blinding: bool,
    field: PrimeField,
    ext_field: QuarticExtensionField | None,
) -> tuple[dict[str, jax.Array], GKRCircuitProof]:
    """Unbatched GKR path (for v0.2 comparison & ablation)."""
    wire_values, remainders = execute_zk_circuit(circuit, wire_inputs, interpret=interpret)

    committed_wire_names = select_committed_wires(circuit)
    padded_tables: dict[str, jax.Array] = {}
    committed_states: dict[str, CommittedTensorState] = {}
    wire_commitments: dict[str, MultilinearCommitment] = {}
    wire_padded_shapes: dict[str, tuple[int, ...]] = {}
    wire_orig_shapes: dict[str, tuple[int, ...]] = {}

    input_set = set(circuit.input_wires)
    for idx, (name, val) in enumerate(wire_values.items()):
        padded_flat, orig_s, pad_s = pad_tensor_for_mle(val, field=field)
        padded_tables[name] = padded_flat
        wire_orig_shapes[name] = orig_s
        wire_padded_shapes[name] = pad_s

        if name in committed_wire_names:
            if precommitted_states and name in precommitted_states:
                st = precommitted_states[name]
            else:
                is_in = name in input_set
                use_salt = salt_inputs if is_in else True
                use_blind = zk_blinding and use_salt
                use_seed = (
                    _derive_child_seed(zk_seed, f"wire_{name}", idx)
                    if (use_salt or use_blind)
                    else None
                )
                st = commit_multilinear(
                    padded_flat,
                    field=field,
                    interpret=interpret,
                    zk_seed=use_seed,
                    zk_blinding=use_blind,
                    num_queries=num_queries,
                )
            committed_states[name] = st
            wire_commitments[name] = st.commitment

    transcript = FiatShamirTranscript("zkjax-gkr-proof-v2", field=field)
    c_hash = circuit.circuit_digest()
    transcript.absorb_bytes("circuit_hash", c_hash)

    for name in sorted(wire_commitments.keys()):
        transcript.absorb_bytes("wire_name", name.encode("utf-8"))
        transcript.absorb_ints("wire_root", wire_commitments[name].hypercube_root)

    public_outputs_field: dict[str, list[int]] = {}
    claims: dict[str, list[tuple[list[int | FP4], int | FP4]]] = defaultdict(list)

    for out_w in circuit.output_wires:
        flat_out = [int(x) for x in np.asarray(wire_values[out_w]).reshape(-1)]
        public_outputs_field[out_w] = flat_out
        transcript.absorb_ints(f"pub_out_{out_w}", flat_out)

    for out_w in circuit.output_wires:
        num_vars_out = int(np.prod(wire_padded_shapes[out_w])).bit_length() - 1
        r_init = _e_squeeze(transcript, num_vars_out, f"init_out_chal_{out_w}", ext_field)
        v_init = _e_eval_base_mle(padded_tables[out_w], r_init, field, ext_field, interpret)
        claims[out_w].append((r_init, v_init))

    output_set = set(circuit.output_wires)
    gate_proofs: list[GateProof] = []
    deferred_logup_proofs: dict[str, DeferredLogUpProof] = {}

    for gate in reversed(circuit.gates):
        out_w = gate.output
        out_claims = claims.pop(out_w, [])
        num_vars_out = int(np.prod(wire_padded_shapes[out_w])).bit_length() - 1
        claim_openings: list[MultilinearOpeningProof] = []
        unused_eval: int | FP4 | None = None

        if out_w in output_set:
            r_out, v_out = out_claims[0]
        elif out_w in committed_states:
            out_state = committed_states[out_w]
            for pt, _ in out_claims:
                op_prf = open_multilinear(
                    out_state, pt, transcript, num_queries=num_queries,
                    field=field, ext_field=ext_field, interpret=interpret
                )
                claim_openings.append(op_prf)
            if out_claims:
                r_out, v_out = out_claims[0]
            else:
                r_out = _e_squeeze(transcript, num_vars_out, f"unused_gate_{gate.gate_id}", ext_field)
                op_prf = open_multilinear(
                    out_state, r_out, transcript, num_queries=num_queries,
                    field=field, ext_field=ext_field, interpret=interpret
                )
                claim_openings.append(op_prf)
                v_out = op_prf.evaluation
        else:
            if len(out_claims) == 1:
                r_out, v_out = out_claims[0]
            elif len(out_claims) == 0:
                r_out = _e_squeeze(transcript, num_vars_out, f"unused_gate_{gate.gate_id}", ext_field)
                v_out = _e_eval_base_mle(padded_tables[out_w], r_out, field, ext_field, interpret)
                unused_eval = v_out
                _e_absorb(transcript, f"unused_val_{gate.gate_id}", [v_out], ext_field)
            else:
                raise RuntimeError(f"Uncommitted wire {out_w} has {len(out_claims)} claims.")

        g_seed = _derive_child_seed(zk_seed, f"gate_{gate.gate_id}", gate.gate_id)

        if gate.op == "matmul":
            in_a, in_b = gate.inputs[0], gate.inputs[1]
            a_is_1d = len(wire_orig_shapes[in_a]) == 1
            b_is_1d = len(wire_orig_shapes[in_b]) == 1
            a_2d = wire_values[in_a][None, :] if a_is_1d else jnp.atleast_2d(wire_values[in_a])
            b_2d = wire_values[in_b][:, None] if b_is_1d else jnp.atleast_2d(wire_values[in_b])
            m_pad = max(2, next_power_of_two(a_2d.shape[0]))
            n_pad = max(2, next_power_of_two(b_2d.shape[1]))
            v_m, v_n = m_pad.bit_length() - 1, n_pad.bit_length() - 1
            z = _e_zero(ext_field)
            if a_is_1d and not b_is_1d:
                r_i, r_j = [z], list(r_out)
            elif not a_is_1d and b_is_1d:
                r_i, r_j = list(r_out), [z]
            else:
                r_i, r_j = list(r_out[:v_m]), list(r_out[v_m : v_m + v_n])
            mm_proof = (
                prove_matmul_sumcheck(a_2d, b_2d, [int(x) for x in r_i], [int(x) for x in r_j], transcript, field=field, interpret=interpret)
                if ext_field is None
                else prove_matmul_sumcheck_fp4(a_2d, b_2d, r_i, r_j, transcript, ext_field=ext_field, interpret=interpret)  # type: ignore[arg-type]
            )
            w_pt_a = list(mm_proof.r_k) if a_is_1d else (r_i + list(mm_proof.r_k))
            w_pt_b = list(mm_proof.r_k) if b_is_1d else (list(mm_proof.r_k) + r_j)
            claims[in_a].append((w_pt_a, mm_proof.a_eval))
            claims[in_b].append((w_pt_b, mm_proof.b_eval))
            gate_proofs.append(
                GateProof(
                    gate_id=gate.gate_id, op=gate.op, challenge_point=list(r_out),
                    claimed_output_eval=v_out, unused_claimed_eval=unused_eval,
                    matmul_proof=mm_proof, claim_openings=claim_openings,
                )
            )
        elif gate.op in ("add", "sub"):
            in_a, in_b = gate.inputs[0], gate.inputs[1]
            pt_a, _ = _project_broadcast_claim(wire_orig_shapes[in_a], wire_orig_shapes[out_w], wire_padded_shapes[out_w], r_out, field, ext_field)
            pt_b, _ = _project_broadcast_claim(wire_orig_shapes[in_b], wire_orig_shapes[out_w], wire_padded_shapes[out_w], r_out, field, ext_field)
            v_a = _e_eval_base_mle(padded_tables[in_a], pt_a, field, ext_field, interpret)
            v_b = _e_eval_base_mle(padded_tables[in_b], pt_b, field, ext_field, interpret)
            _e_absorb(transcript, f"gate_ab_{gate.gate_id}", [v_a, v_b], ext_field)
            claims[in_a].append((pt_a, v_a))
            claims[in_b].append((pt_b, v_b))
            gate_proofs.append(
                GateProof(
                    gate_id=gate.gate_id, op=gate.op, challenge_point=list(r_out),
                    claimed_output_eval=v_out, unused_claimed_eval=unused_eval,
                    claimed_input_evals={"lhs": v_a, "rhs": v_b}, claim_openings=claim_openings,
                )
            )
        elif gate.op == "scalar_mul":
            in_a = gate.inputs[0]
            v_a = _e_eval_base_mle(padded_tables[in_a], r_out, field, ext_field, interpret)
            _e_absorb(transcript, f"gate_scmul_{gate.gate_id}", [v_a], ext_field)
            claims[in_a].append((list(r_out), v_a))
            gate_proofs.append(
                GateProof(
                    gate_id=gate.gate_id, op=gate.op, challenge_point=list(r_out),
                    claimed_output_eval=v_out, unused_claimed_eval=unused_eval,
                    claimed_input_evals={"lhs": v_a}, claim_openings=claim_openings,
                )
            )
        elif gate.op == "transpose":
            in_a = gate.inputs[0]
            m_pad_a, n_pad_a = wire_padded_shapes[in_a]
            v_n, v_m = n_pad_a.bit_length() - 1, m_pad_a.bit_length() - 1
            claims[in_a].append((list(r_out[v_n : v_n + v_m]) + list(r_out[:v_n]), v_out))
            gate_proofs.append(
                GateProof(
                    gate_id=gate.gate_id, op=gate.op, challenge_point=list(r_out),
                    claimed_output_eval=v_out, unused_claimed_eval=unused_eval,
                    claim_openings=claim_openings,
                )
            )
        elif gate.op == "expand_col":
            in_a = gate.inputs[0]
            pt_a = list(r_out[:-1])
            v_a = _e_eval_base_mle(padded_tables[in_a], pt_a, field, ext_field, interpret)
            _e_absorb(transcript, f"gate_expcol_{gate.gate_id}", [v_a], ext_field)
            claims[in_a].append((pt_a, v_a))
            gate_proofs.append(
                GateProof(
                    gate_id=gate.gate_id, op=gate.op, challenge_point=list(r_out),
                    claimed_output_eval=v_out, unused_claimed_eval=unused_eval,
                    claimed_input_evals={"lhs": v_a}, claim_openings=claim_openings,
                )
            )
        elif gate.op == "squeeze_col":
            in_a = gate.inputs[0]
            claims[in_a].append((list(r_out) + [_e_zero(ext_field)], v_out))
            gate_proofs.append(
                GateProof(
                    gate_id=gate.gate_id, op=gate.op, challenge_point=list(r_out),
                    claimed_output_eval=v_out, unused_claimed_eval=unused_eval,
                    claim_openings=claim_openings,
                )
            )
        elif gate.op == "slice_cols":
            in_a = gate.inputs[0]
            pt_a, v_in = _propagate_slice_cols(gate, r_out, v_out, wire_padded_shapes[in_a], ext_field)
            claims[in_a].append((pt_a, v_in))
            gate_proofs.append(
                GateProof(
                    gate_id=gate.gate_id, op=gate.op, challenge_point=list(r_out),
                    claimed_output_eval=v_out, unused_claimed_eval=unused_eval,
                    claim_openings=claim_openings,
                )
            )
        elif gate.op == "concat_cols":
            width = int(gate.params["width"])
            v_w = width.bit_length() - 1
            h_pad = max(2, next_power_of_two(len(gate.inputs)))
            v_h = h_pad.bit_length() - 1
            pad_out = wire_padded_shapes[out_w]
            pt_in = list(r_out[: pad_out[0].bit_length() - 1]) + list(r_out[pad_out[0].bit_length() - 1 + v_h :]) if len(pad_out) == 2 else list(r_out[v_h:])
            in_evals: dict[str, int | FP4] = {}
            ev_list: list[int | FP4] = []
            for h_idx, inp_w in enumerate(gate.inputs):
                ev_h = _e_eval_base_mle(padded_tables[inp_w], pt_in, field, ext_field, interpret)
                in_evals[f"c_{h_idx}"] = ev_h
                ev_list.append(ev_h)
                claims[inp_w].append((pt_in, ev_h))
            _e_absorb(transcript, f"gate_concat_{gate.gate_id}", ev_list, ext_field)
            gate_proofs.append(
                GateProof(
                    gate_id=gate.gate_id, op=gate.op, challenge_point=list(r_out),
                    claimed_output_eval=v_out, unused_claimed_eval=unused_eval,
                    claimed_input_evals=in_evals, claim_openings=claim_openings,
                )
            )
        elif gate.op == "reduce_sum":
            in_a = gate.inputs[0]
            pad_a = wire_padded_shapes[in_a]
            inv_2_e = _e_embed(pow(2, field.modulus - 2, field.modulus), field, ext_field)
            if len(pad_a) == 2:
                v_m, v_n = pad_a[0].bit_length() - 1, pad_a[1].bit_length() - 1
                r_i = list(r_out) if len(wire_padded_shapes[out_w]) == 1 else list(r_out[:v_m])
                pt_a = r_i + [inv_2_e] * v_n
            else:
                pt_a = [inv_2_e] * (pad_a[0].bit_length() - 1)
            v_a = _e_eval_base_mle(padded_tables[in_a], pt_a, field, ext_field, interpret)
            _e_absorb(transcript, f"gate_redsum_{gate.gate_id}", [v_a], ext_field)
            claims[in_a].append((pt_a, v_a))
            gate_proofs.append(
                GateProof(
                    gate_id=gate.gate_id, op=gate.op, challenge_point=list(r_out),
                    claimed_output_eval=v_out, unused_claimed_eval=unused_eval,
                    claimed_input_evals={"lhs": v_a}, claim_openings=claim_openings,
                )
            )
        elif gate.op == "mul":
            in_a, in_b = gate.inputs[0], gate.inputs[1]
            out_orig_s = wire_orig_shapes[out_w]
            a_bcast = jnp.broadcast_to(wire_values[in_a], out_orig_s)
            b_bcast = jnp.broadcast_to(wire_values[in_b], out_orig_s)
            a_exp_flat, _, _ = pad_tensor_for_mle(a_bcast, field=field)
            b_exp_flat, _, _ = pad_tensor_for_mle(b_bcast, field=field)
            if ext_field is None:
                eq_r = build_eq_table([int(c) for c in r_out], field=field)
                had_proof = prove_sumcheck_triple(eq_r, a_exp_flat, b_exp_flat, transcript=transcript, field=field, interpret=interpret)
            else:
                eq_r4 = build_eq_table_fp4(r_out, ext_field=ext_field)  # type: ignore[arg-type]
                had_proof = prove_sumcheck_triple_fp4(eq_r4, a_exp_flat, b_exp_flat, transcript=transcript, ext_field=ext_field, interpret=interpret)
            sc_pt = had_proof.challenges
            pt_a, _ = _project_broadcast_claim(wire_orig_shapes[in_a], out_orig_s, wire_padded_shapes[out_w], sc_pt, field, ext_field)
            pt_b, _ = _project_broadcast_claim(wire_orig_shapes[in_b], out_orig_s, wire_padded_shapes[out_w], sc_pt, field, ext_field)
            v_a = _e_eval_base_mle(padded_tables[in_a], pt_a, field, ext_field, interpret)
            v_b = _e_eval_base_mle(padded_tables[in_b], pt_b, field, ext_field, interpret)
            _e_absorb(transcript, f"gate_mul_ab_{gate.gate_id}", [v_a, v_b], ext_field)
            claims[in_a].append((pt_a, v_a))
            claims[in_b].append((pt_b, v_b))
            gate_proofs.append(
                GateProof(
                    gate_id=gate.gate_id, op=gate.op, challenge_point=list(r_out),
                    claimed_output_eval=v_out, unused_claimed_eval=unused_eval,
                    claimed_input_evals={"lhs": v_a, "rhs": v_b}, hadamard_proof=had_proof,
                    claim_openings=claim_openings,
                )
            )
        elif gate.op == "rescale":
            if ext_field is not None:
                raise ValueError("Unbatched path supports F_p challenges; use batched_pcs=True for F_{p^4}.")
            in_x = gate.inputs[0]
            out_state = committed_states[out_w]
            rem_flat, _, _ = pad_tensor_for_mle(remainders[out_w], field=field)
            rem_state = commit_multilinear(
                rem_flat, field=field, interpret=interpret,
                zk_seed=_derive_child_seed(g_seed, "rem_comm", 0),
                zk_blinding=zk_blinding, num_queries=num_queries,
            )
            transcript.absorb_ints(f"rescale_rem_root_{gate.gate_id}", rem_state.commitment.hypercube_root)
            rem_low, rem_high = circuit.quant_config.remainder_bounds
            rem_range_prf = prove_range_lookup(
                rem_flat, rem_low, rem_high, transcript=transcript, field=field,
                num_queries=num_queries, interpret=interpret, zk_seed=_derive_child_seed(g_seed, "rem_range", 1)
            )
            open_rem_sc = open_multilinear(rem_state, rem_range_prf.sc_point, transcript, num_queries=num_queries, field=field, interpret=interpret)
            y_range_prf = prove_range_lookup(
                padded_tables[out_w], circuit.quant_config.min_int, circuit.quant_config.max_int,
                transcript=transcript, field=field, num_queries=num_queries, interpret=interpret,
                zk_seed=_derive_child_seed(g_seed, "y_range", 2),
            )
            open_y_sc = open_multilinear(out_state, y_range_prf.sc_point, transcript, num_queries=num_queries, field=field, interpret=interpret)
            open_rem_r = open_multilinear(rem_state, r_out, transcript, num_queries=num_queries, field=field, interpret=interpret)
            v_x_raw = (circuit.quant_config.scale * int(v_out) + int(open_rem_r.evaluation)) % field.modulus  # type: ignore[arg-type]
            claims[in_x].append((list(r_out), v_x_raw))
            gate_proofs.append(
                GateProof(
                    gate_id=gate.gate_id, op=gate.op, challenge_point=list(r_out),
                    claimed_output_eval=v_out, unused_claimed_eval=unused_eval,
                    remainder_commitment=rem_state.commitment, rem_range_proof=rem_range_prf,
                    y_range_proof=y_range_prf, claim_openings=claim_openings,
                    wire_openings={"rem_at_sc": open_rem_sc, "y_at_sc": open_y_sc, "rem_at_r": open_rem_r},
                )
            )
        elif gate.op == "activation":
            if ext_field is not None:
                raise ValueError("Unbatched path supports F_p challenges; use batched_pcs=True for F_{p^4}.")
            in_x = gate.inputs[0]
            kind = gate.params["kind"]
            _, table_out = circuit.quant_config.build_activation_table(kind)
            act_zero = int(table_out[0 - circuit.quant_config.min_int]) % field.modulus
            valid_mask_flat = _build_valid_mask_table(wire_orig_shapes[out_w], wire_padded_shapes[out_w])
            y_lookup = field.add(padded_tables[out_w], field.mul((1 - valid_mask_flat) % field.modulus, act_zero))
            act_proof = prove_activation_lookup(
                padded_tables[in_x], y_lookup, activation_kind=kind, quant_config=circuit.quant_config,
                transcript=transcript, num_queries=num_queries, interpret=interpret,
                zk_seed=_derive_child_seed(g_seed, "act_logup", 0),
            )
            w_openings: dict[str, MultilinearOpeningProof] = {}
            if out_w not in output_set:
                w_openings["y_at_sc"] = open_multilinear(
                    committed_states[out_w], act_proof.sc_point, transcript, num_queries=num_queries, field=field, interpret=interpret
                )
            claims[in_x].append((act_proof.sc_point, act_proof.x_eval_at_sc))
            gate_proofs.append(
                GateProof(
                    gate_id=gate.gate_id, op=gate.op, challenge_point=list(r_out),
                    claimed_output_eval=v_out, unused_claimed_eval=unused_eval,
                    activation_proof=act_proof, claim_openings=claim_openings, wire_openings=w_openings,
                )
            )

    leaf_wire_openings: dict[str, list[MultilinearOpeningProof]] = {}
    for w_name in sorted(claims.keys()):
        st = committed_states[w_name]
        leaf_wire_openings[w_name] = [
            open_multilinear(st, pt, transcript, num_queries=num_queries, field=field, ext_field=ext_field, interpret=interpret)
            for pt, _ in claims[w_name]
        ]

    proof = GKRCircuitProof(
        circuit_hash=c_hash,
        wire_commitments=wire_commitments,
        wire_padded_shapes=wire_padded_shapes,
        wire_orig_shapes=wire_orig_shapes,
        gate_proofs=gate_proofs,
        public_outputs_field=public_outputs_field,
        leaf_wire_openings=leaf_wire_openings,
        challenge_field=challenge_field,
        batched_pcs=False,
        zk_blinding=zk_blinding,
        deferred_logup_proofs=deferred_logup_proofs,
    )
    return wire_values, proof


def verify_gkr_circuit(
    circuit: ZKCircuit,
    proof: GKRCircuitProof,
    expected_commitments: dict[str, MultilinearCommitment] | None = None,
    public_inputs: dict[str, jax.Array] | None = None,
    num_queries: int = 4,
    interpret: bool | None = None,
    blowup_factor: int | None = None,
    pow_bits: int | None = None,
) -> bool:
    """Verify a `GKRCircuitProof` (both batched F_{p^4}/F_p and unbatched modes)."""
    field = circuit.quant_config.field
    if proof.circuit_hash != circuit.circuit_digest():
        return False
    if proof.challenge_field not in ("fp", "fp4"):
        return False
    if blowup_factor is not None and proof.blowup_factor != blowup_factor:
        return False
    if pow_bits is not None and proof.pow_bits != pow_bits:
        return False
    if proof.blowup_factor < 2 or (proof.blowup_factor & (proof.blowup_factor - 1)) != 0:
        return False
    if proof.pow_bits < 0:
        return False
    if not _validate_circuit_wire_shapes(circuit, proof.wire_orig_shapes, proof.wire_padded_shapes):
        return False

    ext_field = QuarticExtensionField(field) if proof.challenge_field == "fp4" else None

    if proof.batched_pcs:
        return _verify_gkr_batched(
            circuit=circuit,
            proof=proof,
            expected_commitments=expected_commitments,
            public_inputs=public_inputs,
            num_queries=num_queries,
            interpret=interpret,
            field=field,
            ext_field=ext_field,
        )

    if proof.private_outputs or proof.blowup_factor != 4 or proof.pow_bits != 0:
        return False
    return _verify_gkr_unbatched(
        circuit=circuit,
        proof=proof,
        expected_commitments=expected_commitments,
        public_inputs=public_inputs,
        num_queries=num_queries,
        interpret=interpret,
        field=field,
        ext_field=ext_field,
    )


def _check_expected_and_public_inputs(
    circuit: ZKCircuit,
    proof: GKRCircuitProof,
    expected_commitments: dict[str, MultilinearCommitment] | None,
    public_inputs: dict[str, jax.Array] | None,
    field: PrimeField,
    interpret: bool | None,
) -> bool:
    if expected_commitments:
        for name, expected_comm in expected_commitments.items():
            if name not in proof.wire_commitments:
                return False
            wc = proof.wire_commitments[name]
            if (
                wc.hypercube_root != expected_comm.hypercube_root
                or wc.fri_commitment.lde_root != expected_comm.fri_commitment.lde_root
                or wc.fri_commitment.blowup_factor != expected_comm.fri_commitment.blowup_factor
                or wc.fri_commitment.domain_size != expected_comm.fri_commitment.domain_size
                or wc.num_vars != expected_comm.num_vars
                or wc.num_mask_vars != expected_comm.num_mask_vars
            ):
                return False
    if public_inputs:
        for name, val in public_inputs.items():
            if name not in proof.wire_commitments:
                return False
            padded_flat, _, _ = pad_tensor_for_mle(val, field=field)
            st = commit_multilinear(
                padded_flat,
                blowup_factor=proof.blowup_factor,
                field=field,
                interpret=interpret,
            )
            wc = proof.wire_commitments[name]
            if wc.num_mask_vars != 0 or wc.hypercube_root != st.commitment.hypercube_root:
                return False
    return True


def _build_verified_public_output_tables(
    circuit: ZKCircuit, proof: GKRCircuitProof
) -> tuple[bool, dict[str, np.ndarray]]:
    tables: dict[str, np.ndarray] = {}
    for out_w in circuit.output_wires:
        if out_w not in proof.public_outputs_field or out_w not in proof.wire_orig_shapes:
            return False, {}
        orig_s = proof.wire_orig_shapes[out_w]
        if int(np.prod(orig_s)) != len(proof.public_outputs_field[out_w]):
            return False, {}
        out_arr = jnp.asarray(proof.public_outputs_field[out_w], dtype=jnp.int64).reshape(orig_s)
        padded_flat, _, pad_s = pad_tensor_for_mle(out_arr, field=circuit.quant_config.field)
        if proof.wire_padded_shapes.get(out_w) != pad_s:
            return False, {}
        tables[out_w] = np.asarray(padded_flat, dtype=np.int64)
    return True, tables


def _verify_gkr_batched(
    circuit: ZKCircuit,
    proof: GKRCircuitProof,
    expected_commitments: dict[str, MultilinearCommitment] | None,
    public_inputs: dict[str, jax.Array] | None,
    num_queries: int,
    interpret: bool | None,
    field: PrimeField,
    ext_field: QuarticExtensionField | None,
) -> bool:
    expected_ind = set(circuit.input_wires) | set(circuit.weight_wires)
    if proof.private_outputs:
        expected_ind |= set(circuit.output_wires)
    if set(proof.wire_commitments.keys()) != expected_ind:
        return False
    if not _check_expected_and_public_inputs(
        circuit, proof, expected_commitments, public_inputs, field, interpret
    ):
        return False

    # Validate num_vars, blowup_factor, and ZK blinding slack on all individual commitments
    for name, wc in proof.wire_commitments.items():
        d_vars = int(np.prod(proof.wire_padded_shapes[name])).bit_length() - 1
        if wc.data_num_vars != d_vars:
            return False
        if (
            wc.fri_commitment.blowup_factor != proof.blowup_factor
            or wc.fri_commitment.domain_size != (1 << wc.num_vars) * proof.blowup_factor
        ):
            return False
        if proof.zk_blinding and (name not in circuit.input_wires or wc.num_mask_vars > 0):
            if (1 << wc.num_vars) - (1 << d_vars) < 2 * num_queries:
                return False

    if proof.private_outputs:
        if proof.public_outputs_field:
            return False
        if set(proof.private_output_evals.keys()) != set(circuit.output_wires):
            return False
        pub_tables: dict[str, np.ndarray] = {}
    else:
        if proof.private_output_evals:
            return False
        ok_pub, pub_tables = _build_verified_public_output_tables(circuit, proof)
        if not ok_pub:
            return False

    p1_groups, p2_items, lookups = _describe_batched_commitments(
        circuit, proof.wire_padded_shapes, proof.wire_commitments,
        proof.zk_blinding, num_queries, proof.challenge_field,
        private_outputs=proof.private_outputs,
    )
    if set(proof.phase1_packed_commitments.keys()) != set(p1_groups.keys()):
        return False
    p1_poly_loc: dict[str, tuple[int, int]] = {}
    for k_comm in sorted(p1_groups.keys()):
        keys = p1_groups[k_comm]
        p1c = proof.phase1_packed_commitments[k_comm]
        if (
            p1c.num_polys != len(keys)
            or p1c.num_vars != k_comm
            or p1c.blowup_factor != proof.blowup_factor
            or p1c.domain_size != (1 << k_comm) * proof.blowup_factor
        ):
            return False
        for c_idx, pk in enumerate(keys):
            p1_poly_loc[pk] = (k_comm, c_idx)

    # Replay Transcript v3
    transcript = FiatShamirTranscript("zkjax-gkr-proof-v3", field=field)
    transcript.absorb_bytes("circuit_hash", proof.circuit_hash)
    transcript.absorb_ints(
        "mode_meta",
        [1 if proof.challenge_field == "fp4" else 0, 1, 1 if proof.zk_blinding else 0],
    )
    if proof.blowup_factor != 4 or proof.pow_bits != 0 or proof.private_outputs:
        transcript.absorb_ints(
            "gkr_v04_cfg",
            [proof.blowup_factor, proof.pow_bits, 1 if proof.private_outputs else 0],
        )
    for name in sorted(proof.wire_commitments.keys()):
        wc = proof.wire_commitments[name]
        transcript.absorb_bytes("ind_name", name.encode("utf-8"))
        transcript.absorb_ints("ind_root", wc.fri_commitment.lde_root)
        transcript.absorb_ints("ind_vars", [wc.num_vars, wc.num_mask_vars])

    for k_comm in sorted(proof.phase1_packed_commitments.keys()):
        p1c = proof.phase1_packed_commitments[k_comm]
        transcript.absorb_ints("p1_k", [k_comm, p1c.num_polys, p1c.num_mask_vars])
        transcript.absorb_ints("p1_root", p1c.lde_root)

    if not proof.private_outputs:
        for out_w in circuit.output_wires:
            transcript.absorb_ints(f"pub_out_{out_w}", proof.public_outputs_field[out_w])

    # Phase 2 replay
    qcfg = circuit.quant_config
    output_set = set(circuit.output_wires)
    rem_low, rem_high = qcfg.remainder_bounds

    p2_poly_loc: dict[str, tuple[int, list[int]]] = {}
    p2_expected_polys: dict[int, int] = defaultdict(int)
    num_h_cols = 1 if ext_field is None else 4

    for l_key, gate, role in lookups:
        dlp = proof.deferred_logup_proofs.get(l_key)
        if dlp is None:
            return False
        exp_n_pad = int(np.prod(proof.wire_padded_shapes[gate.output]))
        if dlp.padded_size != exp_n_pad:
            return False
        if role == "rem_range" and (dlp.kind != "__range__" or dlp.low != rem_low or dlp.high != rem_high):
            return False
        if role == "y_range" and (dlp.kind != "__range__" or dlp.low != qcfg.min_int or dlp.high != qcfg.max_int):
            return False
        if role == "act" and (dlp.kind != gate.params["kind"]):
            return False

        d_vars = exp_n_pad.bit_length() - 1
        k_comm = _comm_k_for_data_vars(d_vars, proof.zk_blinding, num_queries)
        start_c = p2_expected_polys[k_comm]
        p2_poly_loc[l_key] = (k_comm, list(range(start_c, start_c + num_h_cols)))
        p2_expected_polys[k_comm] += num_h_cols

        flat_m = [x for pair in dlp.nonzero_multiplicities for x in pair]
        transcript.absorb_bytes("p2_lkey", l_key.encode("utf-8"))
        transcript.absorb_ints("p2_meta", [dlp.padded_size, dlp.low, dlp.high])
        transcript.absorb_ints("p2_mult", flat_m)

    if set(proof.phase2_packed_commitments.keys()) != set(p2_expected_polys.keys()):
        return False

    if ext_field is None:
        lu_beta: int | FP4 = transcript.squeeze_challenge("p2_beta")
        lu_gamma: int | FP4 = transcript.squeeze_challenge("p2_gamma")
    else:
        lu_beta = transcript.squeeze_challenge_fp4("p2_beta")
        lu_gamma = transcript.squeeze_challenge_fp4("p2_gamma")

    for k_comm in sorted(p2_expected_polys.keys()):
        p2c = proof.phase2_packed_commitments[k_comm]
        if (
            p2c.num_polys != p2_expected_polys[k_comm]
            or p2c.num_vars != k_comm
            or p2c.blowup_factor != proof.blowup_factor
            or p2c.domain_size != (1 << k_comm) * proof.blowup_factor
        ):
            return False
        transcript.absorb_ints("p2_k", [k_comm, p2c.num_polys, p2c.num_mask_vars])
        transcript.absorb_ints("p2_root", p2c.lde_root)

    for l_key, _, _ in lookups:
        _e_absorb(transcript, f"p2_wsum_{l_key}", [proof.deferred_logup_proofs[l_key].witness_sum], ext_field)

    # Phase 3 replay
    deferred_claims_by_k: dict[int, list[tuple[str, Any, list[int | FP4], int | FP4]]] = defaultdict(list)

    def add_ind_claim(w_name: str, pt: Sequence[int | FP4], val: int | FP4) -> None:
        k_c = proof.wire_commitments[w_name].num_vars
        deferred_claims_by_k[k_c].append(("ind", w_name, _norm_pt(pt, field, ext_field), _norm_elem(val, field, ext_field)))

    def add_p1_claim(pk: str, pt: Sequence[int | FP4], val: int | FP4) -> None:
        k_c, c_idx = p1_poly_loc[pk]
        deferred_claims_by_k[k_c].append(("p1", c_idx, _norm_pt(pt, field, ext_field), _norm_elem(val, field, ext_field)))

    def add_p2_h_claims(l_key: str, dlp: DeferredLogUpProof) -> None:
        k_c, c_indices = p2_poly_loc[l_key]
        inv2_e = _e_embed(pow(2, field.modulus - 2, field.modulus), field, ext_field)
        half_pt = [inv2_e for _ in dlp.sc_point]
        for ci, ev_sc in zip(c_indices, dlp.h_col_evals_at_sc):
            deferred_claims_by_k[k_c].append(("p2", ci, _norm_pt(dlp.sc_point, field, ext_field), _norm_elem(ev_sc, field, ext_field)))
        for ci, ev_h in zip(c_indices, dlp.h_col_evals_at_half):
            deferred_claims_by_k[k_c].append(("p2", ci, half_pt, _norm_elem(ev_h, field, ext_field)))

    claims: dict[str, list[tuple[list[int | FP4], int | FP4]]] = defaultdict(list)
    for out_w in circuit.output_wires:
        num_vars_out = int(np.prod(proof.wire_padded_shapes[out_w])).bit_length() - 1
        r_init = _e_squeeze(transcript, num_vars_out, f"init_out_chal_{out_w}", ext_field)
        if proof.private_outputs:
            v_init = _norm_elem(proof.private_output_evals[out_w], field, ext_field)
            _e_absorb(transcript, f"priv_out_eval_{out_w}", [v_init], ext_field)
        else:
            v_init = _e_eval_small_scalar(pub_tables[out_w], r_init, field, ext_field)
        claims[out_w].append((r_init, v_init))

    if len(proof.gate_proofs) != len(circuit.gates):
        return False

    for gate, g_proof in zip(reversed(circuit.gates), proof.gate_proofs):
        if gate.gate_id != g_proof.gate_id or gate.op != g_proof.op:
            return False
        out_w = gate.output
        out_claims = claims.pop(out_w, [])
        num_vars_out = int(np.prod(proof.wire_padded_shapes[out_w])).bit_length() - 1

        if out_w in output_set:
            if not out_claims:
                return False
            if proof.private_outputs:
                if len(out_claims) > 1:
                    if len(g_proof.extra_claim_evals) != len(out_claims):
                        return False
                    e_norm = [_norm_elem(x, field, ext_field) for x in g_proof.extra_claim_evals]
                    for (_, val), ev in zip(out_claims, e_norm):
                        if _norm_elem(val, field, ext_field) != ev:
                            return False
                    _e_absorb(transcript, f"priv_out_claims_{gate.gate_id}", e_norm, ext_field)
                elif g_proof.extra_claim_evals:
                    return False
                for pt, val in out_claims:
                    add_ind_claim(out_w, pt, val)
            else:
                if g_proof.extra_claim_evals:
                    return False
                for pt, val in out_claims:
                    ev = _e_eval_small_scalar(pub_tables[out_w], pt, field, ext_field)
                    if _norm_elem(ev, field, ext_field) != _norm_elem(val, field, ext_field):
                        return False
            r_out, v_out = out_claims[0]
        elif f"w:{out_w}" in p1_poly_loc:
            if out_claims:
                if len(g_proof.extra_claim_evals) != len(out_claims):
                    return False
                e_norm = [_norm_elem(x, field, ext_field) for x in g_proof.extra_claim_evals]
                for (_, val), ev in zip(out_claims, e_norm):
                    if _norm_elem(val, field, ext_field) != ev:
                        return False
                _e_absorb(transcript, f"p1_out_claims_{gate.gate_id}", e_norm, ext_field)
                for pt, val in out_claims:
                    add_p1_claim(f"w:{out_w}", pt, val)
                r_out, v_out = out_claims[0]
            else:
                if g_proof.unused_claimed_eval is None or g_proof.extra_claim_evals:
                    return False
                r_out = _e_squeeze(transcript, num_vars_out, f"unused_gate_{gate.gate_id}", ext_field)
                v_out = _norm_elem(g_proof.unused_claimed_eval, field, ext_field)
                _e_absorb(transcript, f"unused_val_{gate.gate_id}", [v_out], ext_field)
                add_p1_claim(f"w:{out_w}", r_out, v_out)
        else:
            if g_proof.extra_claim_evals:
                return False
            if len(out_claims) == 1:
                r_out, v_out = out_claims[0]
            elif len(out_claims) == 0:
                if g_proof.unused_claimed_eval is None:
                    return False
                r_out = _e_squeeze(transcript, num_vars_out, f"unused_gate_{gate.gate_id}", ext_field)
                v_out = _norm_elem(g_proof.unused_claimed_eval, field, ext_field)
                _e_absorb(transcript, f"unused_val_{gate.gate_id}", [v_out], ext_field)
            else:
                return False

        if _norm_pt(g_proof.challenge_point, field, ext_field) != _norm_pt(r_out, field, ext_field):
            return False
        if _norm_elem(g_proof.claimed_output_eval, field, ext_field) != _norm_elem(v_out, field, ext_field):
            return False

        if not _verify_gate_backward_step(
            gate=gate,
            g_proof=g_proof,
            out_w=out_w,
            r_out=r_out,
            v_out=v_out,
            num_vars_out=num_vars_out,
            quant_config=qcfg,
            proof=proof,
            pub_tables=pub_tables,
            output_set=output_set,
            transcript=transcript,
            claims=claims,
            field=field,
            ext_field=ext_field,
            lu_beta=lu_beta,
            lu_gamma=lu_gamma,
            batched=True,
            add_p1_claim=add_p1_claim,
            add_p2_h_claims=add_p2_h_claims,
            add_ind_claim=add_ind_claim,
            num_queries=num_queries,
            interpret=interpret,
        ):
            return False

    allowed_leaves = set(circuit.input_wires) | set(circuit.weight_wires)
    if proof.private_outputs:
        allowed_leaves |= set(circuit.output_wires)
    if not set(claims.keys()).issubset(allowed_leaves):
        return False

    for w_name in sorted(claims.keys()):
        wc = proof.wire_commitments[w_name]
        for pt, val in claims[w_name]:
            deferred_claims_by_k[wc.num_vars].append(
                ("ind", w_name, _norm_pt(pt, field, ext_field), _norm_elem(val, field, ext_field))
            )

    if set(proof.batched_openings.keys()) != set(deferred_claims_by_k.keys()):
        return False

    # Phase 4: Verify ONE Batched Interleaved BaseFold opening per `k_comm` bucket
    for k_comm in sorted(deferred_claims_by_k.keys()):
        bucket = deferred_claims_by_k[k_comm]
        tree_roots: list[tuple[int, int, int, int]] = []
        tree_idx_map: dict[tuple[str, int], int] = {}
        poly_tree_map: list[tuple[int, int, int]] = []
        key_to_u: dict[tuple[str, Any], int] = {}

        for kind, pid, pt, _ in bucket:
            if (kind, pid) in key_to_u:
                continue
            if kind == "ind":
                wc = proof.wire_commitments[pid]
                key_to_u[(kind, pid)] = len(poly_tree_map)
                t_idx = len(tree_roots)
                tree_roots.append(wc.fri_commitment.lde_root)
                poly_tree_map.append((t_idx, 0, wc.num_mask_vars))
        for kind, pid, pt, _ in bucket:
            if (kind, pid) in key_to_u:
                continue
            if kind == "p1":
                key_to_u[(kind, pid)] = len(poly_tree_map)
                if ("p1_tree", k_comm) not in tree_idx_map:
                    tree_idx_map[("p1_tree", k_comm)] = len(tree_roots)
                    tree_roots.append(proof.phase1_packed_commitments[k_comm].lde_root)
                poly_tree_map.append((tree_idx_map[("p1_tree", k_comm)], pid, k_comm - len(pt)))
        for kind, pid, pt, _ in bucket:
            if (kind, pid) in key_to_u:
                continue
            if kind == "p2":
                key_to_u[(kind, pid)] = len(poly_tree_map)
                if ("p2_tree", k_comm) not in tree_idx_map:
                    tree_idx_map[("p2_tree", k_comm)] = len(tree_roots)
                    tree_roots.append(proof.phase2_packed_commitments[k_comm].lde_root)
                poly_tree_map.append((tree_idx_map[("p2_tree", k_comm)], pid, k_comm - len(pt)))

        batch_claims = [
            (key_to_u[(kind, pid)], pt, val) for kind, pid, pt, val in bucket
        ]
        b_prf = proof.batched_openings[k_comm]
        if b_prf.blowup_factor != proof.blowup_factor:
            return False
        if not verify_multilinear_batch(
            tree_roots=tree_roots,
            poly_tree_map=poly_tree_map,
            claims=batch_claims,
            proof=b_prf,
            transcript=transcript,
            num_queries=num_queries,
            field=field,
            ext_field=ext_field,
            interpret=interpret,
            pow_bits=proof.pow_bits,
        ):
            return False

    return True


def _verify_gkr_unbatched(
    circuit: ZKCircuit,
    proof: GKRCircuitProof,
    expected_commitments: dict[str, MultilinearCommitment] | None,
    public_inputs: dict[str, jax.Array] | None,
    num_queries: int,
    interpret: bool | None,
    field: PrimeField,
    ext_field: QuarticExtensionField | None,
) -> bool:
    expected_committed_set = select_committed_wires(circuit)
    if set(proof.wire_commitments.keys()) != expected_committed_set:
        return False
    if not _check_expected_and_public_inputs(
        circuit, proof, expected_commitments, public_inputs, field, interpret
    ):
        return False

    ok_pub, pub_tables = _build_verified_public_output_tables(circuit, proof)
    if not ok_pub:
        return False

    transcript = FiatShamirTranscript("zkjax-gkr-proof-v2", field=field)
    transcript.absorb_bytes("circuit_hash", proof.circuit_hash)

    for name in sorted(proof.wire_commitments.keys()):
        transcript.absorb_bytes("wire_name", name.encode("utf-8"))
        transcript.absorb_ints("wire_root", proof.wire_commitments[name].hypercube_root)

    for out_w in circuit.output_wires:
        transcript.absorb_ints(f"pub_out_{out_w}", proof.public_outputs_field[out_w])

    claims: dict[str, list[tuple[list[int | FP4], int | FP4]]] = defaultdict(list)
    for out_w in circuit.output_wires:
        num_vars_out = int(np.prod(proof.wire_padded_shapes[out_w])).bit_length() - 1
        r_init = _e_squeeze(transcript, num_vars_out, f"init_out_chal_{out_w}", ext_field)
        v_init = _e_eval_small_scalar(pub_tables[out_w], r_init, field, ext_field)
        claims[out_w].append((r_init, v_init))

    if len(proof.gate_proofs) != len(circuit.gates):
        return False

    output_set = set(circuit.output_wires)

    for gate, g_proof in zip(reversed(circuit.gates), proof.gate_proofs):
        if gate.gate_id != g_proof.gate_id or gate.op != g_proof.op:
            return False

        out_w = gate.output
        out_claims = claims.pop(out_w, [])
        num_vars_out = int(np.prod(proof.wire_padded_shapes[out_w])).bit_length() - 1

        if out_w in output_set:
            if not out_claims or g_proof.claim_openings:
                return False
            for pt, val in out_claims:
                ev = _e_eval_small_scalar(pub_tables[out_w], pt, field, ext_field)
                if _norm_elem(ev, field, ext_field) != _norm_elem(val, field, ext_field):
                    return False
            r_out, v_out = out_claims[0]
        elif out_w in proof.wire_commitments:
            out_comm = proof.wire_commitments[out_w]
            if out_claims:
                if len(g_proof.claim_openings) != len(out_claims):
                    return False
                for (pt, val), op_prf in zip(out_claims, g_proof.claim_openings):
                    if _norm_pt(op_prf.point, field, ext_field) != _norm_pt(pt, field, ext_field):
                        return False
                    if _norm_elem(op_prf.evaluation, field, ext_field) != _norm_elem(val, field, ext_field):
                        return False
                    if not verify_multilinear_opening(
                        out_comm, op_prf, transcript, num_queries=num_queries,
                        field=field, ext_field=ext_field, interpret=interpret,
                    ):
                        return False
                r_out, v_out = out_claims[0]
            else:
                if len(g_proof.claim_openings) != 1:
                    return False
                r_out = _e_squeeze(transcript, num_vars_out, f"unused_gate_{gate.gate_id}", ext_field)
                op_prf = g_proof.claim_openings[0]
                if _norm_pt(op_prf.point, field, ext_field) != _norm_pt(r_out, field, ext_field):
                    return False
                if not verify_multilinear_opening(
                    out_comm, op_prf, transcript, num_queries=num_queries,
                    field=field, ext_field=ext_field, interpret=interpret,
                ):
                    return False
                v_out = op_prf.evaluation
        else:
            if g_proof.claim_openings:
                return False
            if len(out_claims) == 1:
                r_out, v_out = out_claims[0]
            elif len(out_claims) == 0:
                r_out = _e_squeeze(transcript, num_vars_out, f"unused_gate_{gate.gate_id}", ext_field)
                v_out = _norm_elem(g_proof.claimed_output_eval, field, ext_field)
                _e_absorb(transcript, f"unused_val_{gate.gate_id}", [v_out], ext_field)
            else:
                return False

        if _norm_pt(g_proof.challenge_point, field, ext_field) != _norm_pt(r_out, field, ext_field):
            return False
        if _norm_elem(g_proof.claimed_output_eval, field, ext_field) != _norm_elem(v_out, field, ext_field):
            return False

        if not _verify_gate_backward_step(
            gate=gate, g_proof=g_proof, out_w=out_w, r_out=r_out, v_out=v_out,
            num_vars_out=num_vars_out, quant_config=circuit.quant_config,
            proof=proof, pub_tables=pub_tables, output_set=output_set,
            transcript=transcript, claims=claims, field=field, ext_field=ext_field,
            lu_beta=0, lu_gamma=0, batched=False, add_p1_claim=None,
            add_p2_h_claims=None, num_queries=num_queries, interpret=interpret,
        ):
            return False

    allowed_leaves = set(circuit.input_wires) | set(circuit.weight_wires)
    if not set(claims.keys()).issubset(allowed_leaves):
        return False
    if set(proof.leaf_wire_openings.keys()) != set(claims.keys()):
        return False

    for w_name in sorted(claims.keys()):
        w_claims = claims[w_name]
        w_openings = proof.leaf_wire_openings[w_name]
        if len(w_openings) != len(w_claims):
            return False
        w_comm = proof.wire_commitments[w_name]
        for (pt, val), op_prf in zip(w_claims, w_openings):
            if _norm_pt(op_prf.point, field, ext_field) != _norm_pt(pt, field, ext_field):
                return False
            if _norm_elem(op_prf.evaluation, field, ext_field) != _norm_elem(val, field, ext_field):
                return False
            if not verify_multilinear_opening(
                w_comm, op_prf, transcript, num_queries=num_queries,
                field=field, ext_field=ext_field, interpret=interpret,
            ):
                return False

    return True


def _verify_gate_backward_step(
    gate: CircuitGate,
    g_proof: GateProof,
    out_w: str,
    r_out: Sequence[int | FP4],
    v_out: int | FP4,
    num_vars_out: int,
    quant_config: QuantConfig,
    proof: GKRCircuitProof,
    pub_tables: dict[str, np.ndarray],
    output_set: set[str],
    transcript: FiatShamirTranscript,
    claims: dict[str, list[tuple[list[int | FP4], int | FP4]]],
    field: PrimeField,
    ext_field: QuarticExtensionField | None,
    lu_beta: int | FP4,
    lu_gamma: int | FP4,
    batched: bool,
    add_p1_claim: Any,
    add_p2_h_claims: Any,
    num_queries: int,
    interpret: bool | None,
    add_ind_claim: Any = None,
) -> bool:
    """Shared backward verifier step for all 13 circuit gate operations."""
    if gate.op == "matmul":
        in_a, in_b = gate.inputs[0], gate.inputs[1]
        mm_proof = g_proof.matmul_proof
        if mm_proof is None:
            return False
        a_is_1d = len(proof.wire_orig_shapes[in_a]) == 1
        b_is_1d = len(proof.wire_orig_shapes[in_b]) == 1
        pad_a_exp = _pad_shape_from_orig(proof.wire_orig_shapes[in_a])
        pad_b_exp = _pad_shape_from_orig(proof.wire_orig_shapes[in_b])
        m_exp = 2 if a_is_1d else pad_a_exp[0]
        k_exp = pad_a_exp[0] if a_is_1d else pad_a_exp[1]
        n_exp = 2 if b_is_1d else pad_b_exp[1]
        if mm_proof.padded_shapes != (m_exp, k_exp, n_exp):
            return False

        if ext_field is None:
            ok_mm, pt_a, pt_b = verify_matmul_sumcheck(
                mm_proof, expected_c_eval=int(v_out), transcript=transcript, field=field  # type: ignore[arg-type]
            )
        else:
            ok_mm, pt_a, pt_b = verify_matmul_sumcheck_fp4(
                mm_proof, expected_c_eval=_norm_elem(v_out, field, ext_field), transcript=transcript, ext_field=ext_field  # type: ignore[arg-type]
            )
        if not ok_mm:
            return False

        z = _e_zero(ext_field)
        ri_n = _norm_pt(mm_proof.r_i, field, ext_field)
        rj_n = _norm_pt(mm_proof.r_j, field, ext_field)
        ro_n = _norm_pt(r_out, field, ext_field)
        if a_is_1d and not b_is_1d:
            if ri_n != [z] or rj_n != ro_n:
                return False
        elif not a_is_1d and b_is_1d:
            if ri_n != ro_n or rj_n != [z]:
                return False
        else:
            if ri_n + rj_n != ro_n:
                return False

        w_pt_a = pt_a[1:] if a_is_1d else pt_a
        w_pt_b = pt_b[:-1] if b_is_1d else pt_b
        claims[in_a].append((w_pt_a, mm_proof.a_eval))
        claims[in_b].append((w_pt_b, mm_proof.b_eval))
        return True

    if gate.op in ("add", "sub"):
        in_a, in_b = gate.inputs[0], gate.inputs[1]
        if "lhs" not in g_proof.claimed_input_evals or "rhs" not in g_proof.claimed_input_evals:
            return False
        v_a = _norm_elem(g_proof.claimed_input_evals["lhs"], field, ext_field)
        v_b = _norm_elem(g_proof.claimed_input_evals["rhs"], field, ext_field)
        _e_absorb(transcript, f"gate_ab_{gate.gate_id}", [v_a, v_b], ext_field)

        pt_a, mask_a = _project_broadcast_claim(
            proof.wire_orig_shapes[in_a], proof.wire_orig_shapes[out_w],
            proof.wire_padded_shapes[out_w], r_out, field, ext_field,
        )
        pt_b, mask_b = _project_broadcast_claim(
            proof.wire_orig_shapes[in_b], proof.wire_orig_shapes[out_w],
            proof.wire_padded_shapes[out_w], r_out, field, ext_field,
        )
        lhs_eff = _e_mul(mask_a, v_a, field, ext_field)
        rhs_eff = _e_mul(mask_b, v_b, field, ext_field)
        exp_c = _e_add(lhs_eff, rhs_eff, field, ext_field) if gate.op == "add" else _e_sub(lhs_eff, rhs_eff, field, ext_field)
        if exp_c != _norm_elem(v_out, field, ext_field):
            return False
        claims[in_a].append((pt_a, v_a))
        claims[in_b].append((pt_b, v_b))
        return True

    if gate.op == "scalar_mul":
        in_a = gate.inputs[0]
        if "lhs" not in g_proof.claimed_input_evals:
            return False
        scalar = _e_embed(int(gate.params["scalar"]) % field.modulus, field, ext_field)
        v_a = _norm_elem(g_proof.claimed_input_evals["lhs"], field, ext_field)
        _e_absorb(transcript, f"gate_scmul_{gate.gate_id}", [v_a], ext_field)
        if _e_mul(v_a, scalar, field, ext_field) != _norm_elem(v_out, field, ext_field):
            return False
        claims[in_a].append((list(r_out), v_a))
        return True

    if gate.op == "transpose":
        in_a = gate.inputs[0]
        pad_a = proof.wire_padded_shapes[in_a]
        if len(pad_a) != 2 or proof.wire_padded_shapes[out_w] != (pad_a[1], pad_a[0]):
            return False
        m_pad_a, n_pad_a = pad_a
        v_n, v_m = n_pad_a.bit_length() - 1, m_pad_a.bit_length() - 1
        claims[in_a].append((list(r_out[v_n : v_n + v_m]) + list(r_out[:v_n]), v_out))
        return True

    if gate.op == "expand_col":
        in_a = gate.inputs[0]
        if "lhs" not in g_proof.claimed_input_evals:
            return False
        pad_a = proof.wire_padded_shapes[in_a]
        if len(pad_a) != 1 or proof.wire_padded_shapes[out_w] != (pad_a[0], 2):
            return False
        v_a = _norm_elem(g_proof.claimed_input_evals["lhs"], field, ext_field)
        _e_absorb(transcript, f"gate_expcol_{gate.gate_id}", [v_a], ext_field)
        col0 = _e_sub(_e_one(ext_field), _norm_elem(r_out[-1], field, ext_field), field, ext_field)
        if _e_mul(col0, v_a, field, ext_field) != _norm_elem(v_out, field, ext_field):
            return False
        claims[in_a].append((list(r_out[:-1]), v_a))
        return True

    if gate.op == "squeeze_col":
        in_a = gate.inputs[0]
        pad_a = proof.wire_padded_shapes[in_a]
        if len(pad_a) != 2 or pad_a[1] != 2 or proof.wire_padded_shapes[out_w] != (pad_a[0],):
            return False
        claims[in_a].append((list(r_out) + [_e_zero(ext_field)], v_out))
        return True

    if gate.op == "slice_cols":
        in_a = gate.inputs[0]
        pt_a, v_in = _propagate_slice_cols(gate, r_out, v_out, proof.wire_padded_shapes[in_a], ext_field)
        claims[in_a].append((pt_a, v_in))
        return True

    if gate.op == "concat_cols":
        width = int(gate.params["width"])
        v_w = width.bit_length() - 1
        h_pad = max(2, next_power_of_two(len(gate.inputs)))
        v_h = h_pad.bit_length() - 1
        pad_out = proof.wire_padded_shapes[out_w]
        if len(pad_out) == 2:
            v_m = pad_out[0].bit_length() - 1
            r_h = list(r_out[v_m : v_m + v_h])
            pt_in = list(r_out[:v_m]) + list(r_out[v_m + v_h :])
        else:
            r_h = list(r_out[:v_h])
            pt_in = list(r_out[v_h:])

        ev_list: list[int | FP4] = []
        acc = _e_zero(ext_field)
        for h_idx, inp_w in enumerate(gate.inputs):
            key = f"c_{h_idx}"
            if key not in g_proof.claimed_input_evals:
                return False
            ev_h = _norm_elem(g_proof.claimed_input_evals[key], field, ext_field)
            ev_list.append(ev_h)
            eq_h = _eq_bits_at_point(h_idx, r_h, field, ext_field)
            acc = _e_add(acc, _e_mul(eq_h, ev_h, field, ext_field), field, ext_field)
            claims[inp_w].append((pt_in, ev_h))
        _e_absorb(transcript, f"gate_concat_{gate.gate_id}", ev_list, ext_field)
        return acc == _norm_elem(v_out, field, ext_field)

    if gate.op == "reduce_sum":
        in_a = gate.inputs[0]
        if "lhs" not in g_proof.claimed_input_evals:
            return False
        v_a = _norm_elem(g_proof.claimed_input_evals["lhs"], field, ext_field)
        _e_absorb(transcript, f"gate_redsum_{gate.gate_id}", [v_a], ext_field)

        pad_a = proof.wire_padded_shapes[in_a]
        inv_2_e = _e_embed(pow(2, field.modulus - 2, field.modulus), field, ext_field)
        one = _e_one(ext_field)
        if len(pad_a) == 2:
            m_pad_a, n_pad_a = pad_a
            v_m, v_n = m_pad_a.bit_length() - 1, n_pad_a.bit_length() - 1
            if len(proof.wire_padded_shapes[out_w]) == 1:
                r_i = list(r_out)
                col0_factor = one
            else:
                r_i = list(r_out[:v_m])
                col0_factor = _e_sub(one, _norm_elem(r_out[v_m], field, ext_field), field, ext_field)
            pt_a = r_i + [inv_2_e] * v_n
            scale_sum = _e_mul(col0_factor, _e_embed(n_pad_a, field, ext_field), field, ext_field)
        else:
            n_pad_a = pad_a[0]
            pt_a = [inv_2_e] * (n_pad_a.bit_length() - 1)
            col0_factor = _e_sub(one, _norm_elem(r_out[0], field, ext_field), field, ext_field)
            scale_sum = _e_mul(col0_factor, _e_embed(n_pad_a, field, ext_field), field, ext_field)

        if _e_mul(scale_sum, v_a, field, ext_field) != _norm_elem(v_out, field, ext_field):
            return False
        claims[in_a].append((pt_a, v_a))
        return True

    if gate.op == "mul":
        in_a, in_b = gate.inputs[0], gate.inputs[1]
        had_proof = g_proof.hadamard_proof
        if had_proof is None:
            return False
        if "lhs" not in g_proof.claimed_input_evals or "rhs" not in g_proof.claimed_input_evals:
            return False
        if _norm_elem(had_proof.claimed_sum, field, ext_field) != _norm_elem(v_out, field, ext_field):
            return False
        if ext_field is None:
            ok_sc, sc_pt = verify_sumcheck_triple(had_proof, num_vars=num_vars_out, transcript=transcript, field=field)
        else:
            ok_sc, sc_pt = verify_sumcheck_triple_fp4(had_proof, num_vars=num_vars_out, transcript=transcript, ext_field=ext_field)
        if not ok_sc:
            return False

        one = _e_one(ext_field)
        eq_val = one
        for r_coord, c_coord in zip(r_out, sc_pt):
            rc = _norm_elem(r_coord, field, ext_field)
            cc = _norm_elem(c_coord, field, ext_field)
            t1 = _e_mul(rc, cc, field, ext_field)
            t2 = _e_mul(_e_sub(one, rc, field, ext_field), _e_sub(one, cc, field, ext_field), field, ext_field)
            eq_val = _e_mul(eq_val, _e_add(t1, t2, field, ext_field), field, ext_field)
        if _norm_elem(had_proof.final_e, field, ext_field) != eq_val:
            return False

        v_a = _norm_elem(g_proof.claimed_input_evals["lhs"], field, ext_field)
        v_b = _norm_elem(g_proof.claimed_input_evals["rhs"], field, ext_field)
        _e_absorb(transcript, f"gate_mul_ab_{gate.gate_id}", [v_a, v_b], ext_field)

        pt_a, mask_a = _project_broadcast_claim(
            proof.wire_orig_shapes[in_a], proof.wire_orig_shapes[out_w],
            proof.wire_padded_shapes[out_w], sc_pt, field, ext_field,
        )
        pt_b, mask_b = _project_broadcast_claim(
            proof.wire_orig_shapes[in_b], proof.wire_orig_shapes[out_w],
            proof.wire_padded_shapes[out_w], sc_pt, field, ext_field,
        )
        if _e_mul(mask_a, v_a, field, ext_field) != _norm_elem(had_proof.final_a, field, ext_field):
            return False
        if _e_mul(mask_b, v_b, field, ext_field) != _norm_elem(had_proof.final_b, field, ext_field):
            return False
        claims[in_a].append((pt_a, v_a))
        claims[in_b].append((pt_b, v_b))
        return True

    if gate.op == "rescale":
        in_x = gate.inputs[0]
        if batched:
            lk_rem = g_proof.deferred_logup_keys.get("rem_range")
            lk_y = g_proof.deferred_logup_keys.get("y_range")
            if lk_rem != f"rem_range:{gate.gate_id}" or lk_y != f"y_range:{gate.gate_id}":
                return False
            dlp_rem = proof.deferred_logup_proofs.get(lk_rem)
            dlp_y = proof.deferred_logup_proofs.get(lk_y)
            if dlp_rem is None or dlp_y is None or g_proof.rem_eval_at_r is None:
                return False
            ok_rem, _ = verify_deferred_logup_sumcheck(
                dlp_rem, lu_beta, lu_gamma, quant_config, transcript,
                ext_field=ext_field, label_prefix=f"rem_lu_{gate.gate_id}",
            )
            if not ok_rem:
                return False
            add_p1_claim(f"r:{gate.gate_id}", dlp_rem.sc_point, dlp_rem.val_evals_at_sc[0])
            add_p2_h_claims(lk_rem, dlp_rem)

            ok_y, _ = verify_deferred_logup_sumcheck(
                dlp_y, lu_beta, lu_gamma, quant_config, transcript,
                ext_field=ext_field, label_prefix=f"y_lu_{gate.gate_id}",
            )
            if not ok_y:
                return False
            if out_w in output_set and proof.private_outputs:
                add_ind_claim(out_w, dlp_y.sc_point, dlp_y.val_evals_at_sc[0])
            else:
                if out_w in output_set:
                    pub_y_ev = _e_eval_small_scalar(pub_tables[out_w], dlp_y.sc_point, field, ext_field)
                    if _norm_elem(pub_y_ev, field, ext_field) != _norm_elem(dlp_y.val_evals_at_sc[0], field, ext_field):
                        return False
                add_p1_claim(f"w:{out_w}", dlp_y.sc_point, dlp_y.val_evals_at_sc[0])
            add_p2_h_claims(lk_y, dlp_y)

            rem_r = _norm_elem(g_proof.rem_eval_at_r, field, ext_field)
            _e_absorb(transcript, f"rescale_rem_r_{gate.gate_id}", [rem_r], ext_field)
            add_p1_claim(f"r:{gate.gate_id}", r_out, rem_r)

            scale_e = _e_embed(quant_config.scale, field, ext_field)
            v_x_raw = _e_add(_e_mul(scale_e, v_out, field, ext_field), rem_r, field, ext_field)
            claims[in_x].append((list(r_out), v_x_raw))
            return True

        # Unbatched F_p fallback
        rem_comm = g_proof.remainder_commitment
        rem_range_prf = g_proof.rem_range_proof
        y_range_prf = g_proof.y_range_proof
        if rem_comm is None or rem_range_prf is None or y_range_prf is None or out_w not in proof.wire_commitments:
            return False
        out_comm = proof.wire_commitments[out_w]
        transcript.absorb_ints(f"rescale_rem_root_{gate.gate_id}", rem_comm.hypercube_root)
        rem_low, rem_high = quant_config.remainder_bounds
        if not verify_range_lookup(
            rem_range_prf, expected_low=rem_low, expected_high=rem_high,
            transcript=transcript, field=field, num_queries=num_queries, interpret=interpret,
        ):
            return False
        open_rem_sc = g_proof.wire_openings.get("rem_at_sc")
        if (
            open_rem_sc is None or open_rem_sc.point != rem_range_prf.sc_point
            or int(open_rem_sc.evaluation) % field.modulus != int(rem_range_prf.v_eval_at_sc) % field.modulus  # type: ignore[arg-type]
        ):
            return False
        if not verify_multilinear_opening(rem_comm, open_rem_sc, transcript, num_queries=num_queries, field=field, interpret=interpret):
            return False

        if not verify_range_lookup(
            y_range_prf, expected_low=quant_config.min_int, expected_high=quant_config.max_int,
            transcript=transcript, field=field, num_queries=num_queries, interpret=interpret,
        ):
            return False
        open_y_sc = g_proof.wire_openings.get("y_at_sc")
        if (
            open_y_sc is None or open_y_sc.point != y_range_prf.sc_point
            or int(open_y_sc.evaluation) % field.modulus != int(y_range_prf.v_eval_at_sc) % field.modulus  # type: ignore[arg-type]
        ):
            return False
        if not verify_multilinear_opening(out_comm, open_y_sc, transcript, num_queries=num_queries, field=field, interpret=interpret):
            return False

        open_rem_r = g_proof.wire_openings.get("rem_at_r")
        if open_rem_r is None or open_rem_r.point != r_out:
            return False
        if not verify_multilinear_opening(rem_comm, open_rem_r, transcript, num_queries=num_queries, field=field, interpret=interpret):
            return False

        v_x_raw = (quant_config.scale * int(v_out) + int(open_rem_r.evaluation)) % field.modulus  # type: ignore[arg-type]
        claims[in_x].append((list(r_out), v_x_raw))
        return True

    if gate.op == "activation":
        in_x = gate.inputs[0]
        kind = gate.params["kind"]
        _, table_out = quant_config.build_activation_table(kind)
        act_zero = _e_embed(int(table_out[0 - quant_config.min_int]) % field.modulus, field, ext_field)

        if batched:
            lk_act = g_proof.deferred_logup_keys.get("act")
            if lk_act != f"act:{gate.gate_id}":
                return False
            dlp_act = proof.deferred_logup_proofs.get(lk_act)
            if dlp_act is None:
                return False
            ok_act, _ = verify_deferred_logup_sumcheck(
                dlp_act, lu_beta, lu_gamma, quant_config, transcript,
                ext_field=ext_field, label_prefix=f"act_lu_{gate.gate_id}",
            )
            if not ok_act:
                return False
            add_p2_h_claims(lk_act, dlp_act)

            x_ev_sc = _norm_elem(dlp_act.val_evals_at_sc[0], field, ext_field)
            y_lookup_sc = _norm_elem(dlp_act.val_evals_at_sc[1], field, ext_field)
            valid_mask_ev = _eval_valid_mask_mle(
                proof.wire_orig_shapes[out_w], proof.wire_padded_shapes[out_w],
                dlp_act.sc_point, field, ext_field,
            )
            one_minus_m = _e_sub(_e_one(ext_field), valid_mask_ev, field, ext_field)
            pad_corr = _e_mul(one_minus_m, act_zero, field, ext_field)

            if out_w in output_set and not proof.private_outputs:
                y_tab_ev = _e_eval_small_scalar(pub_tables[out_w], dlp_act.sc_point, field, ext_field)
                if _e_add(y_tab_ev, pad_corr, field, ext_field) != y_lookup_sc:
                    return False
            elif out_w in output_set and proof.private_outputs:
                y_tab_ev = _e_sub(y_lookup_sc, pad_corr, field, ext_field)
                add_ind_claim(out_w, dlp_act.sc_point, y_tab_ev)
            else:
                y_tab_ev = _e_sub(y_lookup_sc, pad_corr, field, ext_field)
                add_p1_claim(f"w:{out_w}", dlp_act.sc_point, y_tab_ev)

            claims[in_x].append((list(dlp_act.sc_point), x_ev_sc))
            return True

        # Unbatched F_p fallback
        act_proof = g_proof.activation_proof
        if act_proof is None or act_proof.activation_kind != kind:
            return False
        if not verify_activation_lookup(
            act_proof, quant_config=quant_config, transcript=transcript,
            num_queries=num_queries, interpret=interpret,
        ):
            return False
        if out_w in output_set:
            y_table_eval = evaluate_mle_scalar(pub_tables[out_w], [int(x) for x in act_proof.sc_point], field=field)
        else:
            open_y_sc = g_proof.wire_openings.get("y_at_sc")
            if open_y_sc is None or open_y_sc.point != act_proof.sc_point:
                return False
            if not verify_multilinear_opening(
                proof.wire_commitments[out_w], open_y_sc, transcript,
                num_queries=num_queries, field=field, interpret=interpret,
            ):
                return False
            y_table_eval = int(open_y_sc.evaluation) % field.modulus  # type: ignore[arg-type]

        valid_mask_eval = int(_eval_valid_mask_mle(proof.wire_orig_shapes[out_w], proof.wire_padded_shapes[out_w], act_proof.sc_point, field, None))
        exp_y = (y_table_eval + (1 - valid_mask_eval) * int(act_zero)) % field.modulus  # type: ignore[arg-type]
        if exp_y != int(act_proof.y_eval_at_sc) % field.modulus:  # type: ignore[arg-type]
            return False
        claims[in_x].append((list(act_proof.sc_point), act_proof.x_eval_at_sc))
        return True

    return False
