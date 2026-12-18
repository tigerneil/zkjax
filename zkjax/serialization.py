"""Compact canonical binary wire serialization for `zkjax` circuits, commitments, and proofs."""

from __future__ import annotations

import struct
from typing import Any, Sequence
import jax.numpy as jnp
import numpy as np

from zkjax.field import BABYBEAR, FP4, MERSENNE31, PrimeField
from zkjax.pcs.fri import (
    BatchedMultilinearOpeningProof,
    FRICommitment,
    MultilinearCommitment,
    MultilinearOpeningProof,
    PackedMultilinearCommitment,
)
from zkjax.pcs.merkle import MerkleOpening
from zkjax.pallas_kernels.hash_kernels import poseidon2_hash_leaf_single
from zkjax.proofs.gkr import CircuitGate, GKRCircuitProof, GateProof, ZKCircuit
from zkjax.proofs.lookup import DeferredLogUpProof, LogUpActivationProof, LogUpRangeProof
from zkjax.proofs.sumcheck import (
    MatMulSumcheckProof,
    SumcheckProductProof,
    SumcheckTripleProof,
)
from zkjax.quantization import QuantConfig

_WIRE_MAGIC_CIRCUIT = b"ZKJC\x00\x03"
_WIRE_MAGIC_PROOF = b"ZKJP\x00\x04"
_WIRE_MAGIC_PROOF_V3 = b"ZKJP\x00\x03"
_WIRE_MAGIC_MODEL = b"ZKJM\x00\x03"
_WIRE_MAGIC_RECEIPT = b"ZKJR\x00\x04"
_WIRE_MAGIC_RECEIPT_V3 = b"ZKJR\x00\x03"
_WIRE_MAGIC_PIPELINE_COMMIT = b"ZKJPC\x04"
_WIRE_MAGIC_CHAINED_RECEIPT = b"ZKJCH\x04"
_WIRE_MAGIC_AUDIT_BUNDLE = b"ZKJAB\x04"


def _field_from_spec(name: str, modulus: int) -> PrimeField:
    if name == BABYBEAR.name and modulus == BABYBEAR.modulus:
        return BABYBEAR
    if name == MERSENNE31.name and modulus == MERSENNE31.modulus:
        return MERSENNE31
    raise ValueError(f"Unsupported serialized field: {name!r} (p={modulus})")


class _BinWriter:
    def __init__(self, modulus: int = BABYBEAR.modulus) -> None:
        self.buf = bytearray()
        self.modulus = modulus
        self.small = modulus < (1 << 32)

    def u8(self, v: int) -> None:
        self.buf.extend(struct.pack("<B", v))

    def bool(self, v: bool) -> None:
        self.u8(1 if v else 0)

    def u16(self, v: int) -> None:
        self.buf.extend(struct.pack("<H", v))

    def u32(self, v: int) -> None:
        self.buf.extend(struct.pack("<I", v))

    def i32(self, v: int) -> None:
        self.buf.extend(struct.pack("<i", v))

    def i64(self, v: int) -> None:
        self.buf.extend(struct.pack("<q", v))

    def u64(self, v: int) -> None:
        self.buf.extend(struct.pack("<Q", v))

    def f64(self, v: float) -> None:
        self.buf.extend(struct.pack("<d", float(v)))

    def raw_bytes(self, data: bytes) -> None:
        self.u32(len(data))
        self.buf.extend(data)

    def text(self, s: str) -> None:
        self.raw_bytes(s.encode("utf-8"))

    def fe(self, v: int) -> None:
        vv = int(v) % self.modulus
        if self.small:
            self.buf.extend(struct.pack("<I", vv))
        else:
            self.buf.extend(struct.pack("<Q", vv))

    def digest(self, d: tuple[int, int, int, int]) -> None:
        for x in d:
            self.fe(x)

    def eval_val(self, v: int | FP4, is_fp4: bool) -> None:
        if is_fp4:
            if isinstance(v, (tuple, list)):
                for c in v:
                    self.fe(c)
            else:
                self.fe(int(v))
                self.fe(0)
                self.fe(0)
                self.fe(0)
        else:
            self.fe(int(v))  # type: ignore[arg-type]

    def eval_list(self, vals: Sequence[int | FP4], is_fp4: bool) -> None:
        self.u32(len(vals))
        for v in vals:
            self.eval_val(v, is_fp4)

    def shape(self, s: tuple[int, ...]) -> None:
        self.u8(len(s))
        for d in s:
            self.u32(d)


class _BinReader:
    def __init__(self, data: bytes | bytearray | memoryview, modulus: int = BABYBEAR.modulus) -> None:
        self.mv = memoryview(data)
        self.pos = 0
        self.modulus = modulus
        self.small = modulus < (1 << 32)

    def _take(self, n: int) -> memoryview:
        if n < 0 or self.pos + n > len(self.mv):
            raise ValueError("Truncated or corrupted zkjax binary payload.")
        sl = self.mv[self.pos : self.pos + n]
        self.pos += n
        return sl

    def u8(self) -> int:
        return struct.unpack("<B", self._take(1))[0]

    def bool(self) -> bool:
        b = self.u8()
        if b not in (0, 1):
            raise ValueError(f"Invalid boolean byte {b} in payload.")
        return b == 1

    def u16(self) -> int:
        return struct.unpack("<H", self._take(2))[0]

    def u32(self) -> int:
        return struct.unpack("<I", self._take(4))[0]

    def i32(self) -> int:
        return struct.unpack("<i", self._take(4))[0]

    def i64(self) -> int:
        return struct.unpack("<q", self._take(8))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self._take(8))[0]

    def f64(self) -> float:
        return struct.unpack("<d", self._take(8))[0]

    def raw_bytes(self) -> bytes:
        ln = self.u32()
        return bytes(self._take(ln))

    def text(self) -> str:
        try:
            return self.raw_bytes().decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("Invalid UTF-8 string in payload.") from exc

    def fe(self) -> int:
        val = (
            struct.unpack("<I", self._take(4))[0]
            if self.small
            else struct.unpack("<Q", self._take(8))[0]
        )
        return val % self.modulus

    def digest(self) -> tuple[int, int, int, int]:
        return (self.fe(), self.fe(), self.fe(), self.fe())

    def eval_val(self, is_fp4: bool) -> int | FP4:
        if is_fp4:
            return (self.fe(), self.fe(), self.fe(), self.fe())
        return self.fe()

    def eval_list(self, is_fp4: bool) -> list[int | FP4]:
        n = self.u32()
        return [self.eval_val(is_fp4) for _ in range(n)]

    def shape(self) -> tuple[int, ...]:
        nd = self.u8()
        return tuple(self.u32() for _ in range(nd))


def _write_merkle_opening(w: _BinWriter, op: MerkleOpening) -> None:
    w.u32(op.index)
    w.u16(len(op.leaf_value))
    for v in op.leaf_value:
        w.fe(v)
    w.u8(len(op.siblings))
    for sib in op.siblings:
        w.digest(sib)


def _read_merkle_opening(r: _BinReader) -> MerkleOpening:
    idx = r.u32()
    l_len = r.u16()
    leaf_val = [r.fe() for _ in range(l_len)]
    n_sib = r.u8()
    sibs = [r.digest() for _ in range(n_sib)]
    leaf_dig = poseidon2_hash_leaf_single(leaf_val, r.modulus)
    return MerkleOpening(
        index=idx, leaf_value=leaf_val, leaf_digest=leaf_dig, siblings=sibs
    )


def _write_ml_commitment(w: _BinWriter, c: MultilinearCommitment) -> None:
    w.digest(c.fri_commitment.lde_root)
    w.u32(c.fri_commitment.degree_bound)
    w.u16(c.fri_commitment.blowup_factor)
    w.u32(c.fri_commitment.domain_size)
    w.u8(c.num_vars)
    w.u8(c.num_mask_vars)
    w.shape(c.original_shape)


def _read_ml_commitment(r: _BinReader) -> MultilinearCommitment:
    root = r.digest()
    deg = r.u32()
    blowup = r.u16()
    dom = r.u32()
    nv = r.u8()
    mv = r.u8()
    orig_s = r.shape()
    fc = FRICommitment(
        lde_root=root, degree_bound=deg, blowup_factor=blowup, domain_size=dom
    )
    return MultilinearCommitment(
        hypercube_root=root,
        fri_commitment=fc,
        num_vars=nv,
        original_shape=orig_s,
        num_mask_vars=mv,
    )


def _write_packed_commitment(w: _BinWriter, c: PackedMultilinearCommitment) -> None:
    w.digest(c.lde_root)
    w.u16(c.num_polys)
    w.u8(c.num_vars)
    w.u16(c.blowup_factor)
    w.u32(c.domain_size)
    w.u8(c.num_mask_vars)


def _read_packed_commitment(r: _BinReader) -> PackedMultilinearCommitment:
    return PackedMultilinearCommitment(
        lde_root=r.digest(),
        num_polys=r.u16(),
        num_vars=r.u8(),
        blowup_factor=r.u16(),
        domain_size=r.u32(),
        num_mask_vars=r.u8(),
    )


def _write_sc2(w: _BinWriter, prf: SumcheckProductProof) -> None:
    is_fp4 = prf.challenge_field == "fp4"
    w.bool(is_fp4)
    w.eval_val(prf.claimed_sum, is_fp4)
    w.u16(len(prf.round_evals))
    for r0, r1, r2 in prf.round_evals:
        w.eval_val(r0, is_fp4)
        w.eval_val(r1, is_fp4)
        w.eval_val(r2, is_fp4)
    w.eval_list(prf.challenges, is_fp4)
    w.eval_val(prf.final_a, is_fp4)
    w.eval_val(prf.final_b, is_fp4)


def _read_sc2(r: _BinReader) -> SumcheckProductProof:
    is_fp4 = r.bool()
    csum = r.eval_val(is_fp4)
    nr = r.u16()
    revals = [(r.eval_val(is_fp4), r.eval_val(is_fp4), r.eval_val(is_fp4)) for _ in range(nr)]
    chals = r.eval_list(is_fp4)
    fa = r.eval_val(is_fp4)
    fb = r.eval_val(is_fp4)
    return SumcheckProductProof(
        claimed_sum=csum,
        round_evals=revals,
        challenges=chals,
        final_a=fa,
        final_b=fb,
        challenge_field="fp4" if is_fp4 else "fp",
    )


def _write_sc3(w: _BinWriter, prf: SumcheckTripleProof) -> None:
    is_fp4 = prf.challenge_field == "fp4"
    w.bool(is_fp4)
    w.eval_val(prf.claimed_sum, is_fp4)
    w.u16(len(prf.round_evals))
    for r0, r1, r2, r3 in prf.round_evals:
        w.eval_val(r0, is_fp4)
        w.eval_val(r1, is_fp4)
        w.eval_val(r2, is_fp4)
        w.eval_val(r3, is_fp4)
    w.eval_list(prf.challenges, is_fp4)
    w.eval_val(prf.final_e, is_fp4)
    w.eval_val(prf.final_a, is_fp4)
    w.eval_val(prf.final_b, is_fp4)


def _read_sc3(r: _BinReader) -> SumcheckTripleProof:
    is_fp4 = r.bool()
    csum = r.eval_val(is_fp4)
    nr = r.u16()
    revals = [
        (r.eval_val(is_fp4), r.eval_val(is_fp4), r.eval_val(is_fp4), r.eval_val(is_fp4))
        for _ in range(nr)
    ]
    chals = r.eval_list(is_fp4)
    fe = r.eval_val(is_fp4)
    fa = r.eval_val(is_fp4)
    fb = r.eval_val(is_fp4)
    return SumcheckTripleProof(
        claimed_sum=csum,
        round_evals=revals,
        challenges=chals,
        final_e=fe,
        final_a=fa,
        final_b=fb,
        challenge_field="fp4" if is_fp4 else "fp",
    )


def _write_ml_opening(w: _BinWriter, op: MultilinearOpeningProof) -> None:
    is_fp4 = op.challenge_field == "fp4"
    w.bool(is_fp4)
    w.eval_list(op.point, is_fp4)
    w.eval_val(op.evaluation, is_fp4)
    w.u16(len(op.sumcheck_round_evals))
    for a, b, c in op.sumcheck_round_evals:
        w.eval_val(a, is_fp4)
        w.eval_val(b, is_fp4)
        w.eval_val(c, is_fp4)
    w.u16(len(op.fold_roots))
    for rt in op.fold_roots:
        w.digest(rt)
    w.eval_val(op.final_constant, is_fp4)
    w.u32(op.degree_bound)
    w.u16(op.blowup_factor)
    w.u16(len(op.query_openings))
    for tr in op.query_openings:
        w.u16(len(tr))
        for m in tr:
            _write_merkle_opening(w, m)
    w.u8(op.pow_bits)
    w.u64(op.pow_nonce)


def _read_ml_opening(r: _BinReader, wire_version: int = 4) -> MultilinearOpeningProof:
    is_fp4 = r.bool()
    pt = r.eval_list(is_fp4)
    ev = r.eval_val(is_fp4)
    nr = r.u16()
    sc = [(r.eval_val(is_fp4), r.eval_val(is_fp4), r.eval_val(is_fp4)) for _ in range(nr)]
    n_roots = r.u16()
    roots = [r.digest() for _ in range(n_roots)]
    fc = r.eval_val(is_fp4)
    deg = r.u32()
    blow = r.u16()
    nq = r.u16()
    q_ops = []
    for _ in range(nq):
        nt = r.u16()
        q_ops.append([_read_merkle_opening(r) for _ in range(nt)])
    pow_bits = r.u8() if wire_version >= 4 else 0
    pow_nonce = r.u64() if wire_version >= 4 else 0
    return MultilinearOpeningProof(
        point=pt,
        evaluation=ev,
        sumcheck_round_evals=sc,
        fold_roots=roots,
        final_constant=fc,
        query_openings=q_ops,
        degree_bound=deg,
        blowup_factor=blow,
        challenge_field="fp4" if is_fp4 else "fp",
        pow_bits=pow_bits,
        pow_nonce=pow_nonce,
    )


def _write_batched_opening(w: _BinWriter, b: BatchedMultilinearOpeningProof) -> None:
    is_fp4 = b.challenge_field == "fp4"
    w.u8(b.num_vars)
    w.u16(b.blowup_factor)
    w.u32(b.domain_size)
    w.bool(is_fp4)
    w.eval_list(b.claim_evals_at_z, is_fp4)
    w.u16(len(b.batch_sumcheck_round_evals))
    for r0, r1, r2 in b.batch_sumcheck_round_evals:
        w.eval_val(r0, is_fp4)
        w.eval_val(r1, is_fp4)
        w.eval_val(r2, is_fp4)
    w.eval_list(b.z_star, is_fp4)
    w.eval_val(b.combined_eval_at_z, is_fp4)
    w.u16(len(b.basefold_sumcheck_round_evals))
    for r0, r1, r2 in b.basefold_sumcheck_round_evals:
        w.eval_val(r0, is_fp4)
        w.eval_val(r1, is_fp4)
        w.eval_val(r2, is_fp4)
    w.u16(len(b.fold_roots))
    for rt in b.fold_roots:
        w.digest(rt)
    w.eval_val(b.final_constant, is_fp4)
    w.u16(len(b.layer0_tree_openings))
    for q_l0 in b.layer0_tree_openings:
        w.u16(len(q_l0))
        for m in q_l0:
            _write_merkle_opening(w, m)
    w.u16(len(b.folded_layer_openings))
    for q_sub in b.folded_layer_openings:
        w.u16(len(q_sub))
        for m in q_sub:
            _write_merkle_opening(w, m)
    w.u8(b.pow_bits)
    w.u64(b.pow_nonce)


def _read_batched_opening(r: _BinReader, wire_version: int = 4) -> BatchedMultilinearOpeningProof:
    nv = r.u8()
    blow = r.u16()
    dom = r.u32()
    is_fp4 = r.bool()
    evals_z = r.eval_list(is_fp4)
    n_bsc = r.u16()
    bsc = [(r.eval_val(is_fp4), r.eval_val(is_fp4), r.eval_val(is_fp4)) for _ in range(n_bsc)]
    z_star = r.eval_list(is_fp4)
    comb_ev = r.eval_val(is_fp4)
    n_bfsc = r.u16()
    bfsc = [(r.eval_val(is_fp4), r.eval_val(is_fp4), r.eval_val(is_fp4)) for _ in range(n_bfsc)]
    n_roots = r.u16()
    roots = [r.digest() for _ in range(n_roots)]
    fc = r.eval_val(is_fp4)
    nl0 = r.u16()
    l0_ops = []
    for _ in range(nl0):
        nt = r.u16()
        l0_ops.append([_read_merkle_opening(r) for _ in range(nt)])
    nfl = r.u16()
    fl_ops = []
    for _ in range(nfl):
        ns = r.u16()
        fl_ops.append([_read_merkle_opening(r) for _ in range(ns)])
    pow_bits = r.u8() if wire_version >= 4 else 0
    pow_nonce = r.u64() if wire_version >= 4 else 0
    return BatchedMultilinearOpeningProof(
        num_vars=nv,
        blowup_factor=blow,
        domain_size=dom,
        challenge_field="fp4" if is_fp4 else "fp",
        claim_evals_at_z=evals_z,
        batch_sumcheck_round_evals=bsc,
        z_star=z_star,
        combined_eval_at_z=comb_ev,
        basefold_sumcheck_round_evals=bfsc,
        fold_roots=roots,
        final_constant=fc,
        layer0_tree_openings=l0_ops,
        folded_layer_openings=fl_ops,
        pow_bits=pow_bits,
        pow_nonce=pow_nonce,
    )


def _write_sparse_mults(w: _BinWriter, mults: Sequence[tuple[int, int]]) -> None:
    w.u32(len(mults))
    for idx, cnt in mults:
        w.u32(idx)
        w.u32(cnt)


def _read_sparse_mults(r: _BinReader) -> list[tuple[int, int]]:
    n = r.u32()
    return [(r.u32(), r.u32()) for _ in range(n)]


def _write_deferred_logup(w: _BinWriter, d: DeferredLogUpProof, is_fp4: bool) -> None:
    w.text(d.kind)
    w.u32(d.padded_size)
    w.i64(d.low)
    w.i64(d.high)
    _write_sparse_mults(w, d.nonzero_multiplicities)
    w.eval_val(d.witness_sum, is_fp4)
    _write_sc3(w, d.reciprocal_sumcheck)
    w.eval_list(d.sc_point, is_fp4)
    w.eval_list(d.val_evals_at_sc, is_fp4)
    w.eval_list(d.h_col_evals_at_sc, is_fp4)
    w.eval_list(d.h_col_evals_at_half, is_fp4)


def _read_deferred_logup(r: _BinReader, is_fp4: bool) -> DeferredLogUpProof:
    kind = r.text()
    pad_sz = r.u32()
    low = r.i64()
    high = r.i64()
    mults = _read_sparse_mults(r)
    w_sum = r.eval_val(is_fp4)
    sc3 = _read_sc3(r)
    sc_pt = r.eval_list(is_fp4)
    val_evs = r.eval_list(is_fp4)
    hsc = r.eval_list(is_fp4)
    hhalf = r.eval_list(is_fp4)
    return DeferredLogUpProof(
        kind=kind,
        padded_size=pad_sz,
        nonzero_multiplicities=mults,
        witness_sum=w_sum,
        reciprocal_sumcheck=sc3,
        sc_point=sc_pt,
        val_evals_at_sc=val_evs,
        h_col_evals_at_sc=hsc,
        h_col_evals_at_half=hhalf,
        low=low,
        high=high,
    )


def _write_circuit_into(w: _BinWriter, c: ZKCircuit) -> None:
    q = c.quant_config
    w.text(q.field.name)
    w.u64(q.field.modulus)
    w.u8(q.frac_bits)
    w.u8(q.table_bits)
    w.u32(len(c.input_wires))
    for s in c.input_wires:
        w.text(s)
    w.u32(len(c.weight_wires))
    for s in c.weight_wires:
        w.text(s)
    w.u32(len(c.output_wires))
    for s in c.output_wires:
        w.text(s)
    w.u32(len(c.gates))
    for g in c.gates:
        w.u32(g.gate_id)
        w.text(g.op)
        w.u16(len(g.inputs))
        for inp in g.inputs:
            w.text(inp)
        w.text(g.output)
        w.u16(len(g.params))
        for k, v in sorted(g.params.items()):
            w.text(k)
            if isinstance(v, bool):
                w.u8(0)
                w.bool(v)
            elif isinstance(v, int):
                w.u8(1)
                w.i64(v)
            elif isinstance(v, str):
                w.u8(2)
                w.text(v)
            else:
                raise TypeError(f"Unsupported serialized gate param {k!r}: {type(v)}")


def _read_circuit_from(r: _BinReader) -> ZKCircuit:
    fname = r.text()
    fmod = r.u64()
    field = _field_from_spec(fname, fmod)
    r.modulus = field.modulus
    r.small = field.modulus < (1 << 32)
    frac_bits = r.u8()
    table_bits = r.u8()
    n_in = r.u32()
    inputs = [r.text() for _ in range(n_in)]
    n_w = r.u32()
    weights = [r.text() for _ in range(n_w)]
    n_out = r.u32()
    outputs = [r.text() for _ in range(n_out)]
    n_g = r.u32()
    gates: list[CircuitGate] = []
    for _ in range(n_g):
        gid = r.u32()
        op = r.text()
        ni = r.u16()
        g_ins = tuple(r.text() for _ in range(ni))
        g_out = r.text()
        np_cnt = r.u16()
        params: dict[str, Any] = {}
        for _ in range(np_cnt):
            pk = r.text()
            ptag = r.u8()
            if ptag == 0:
                params[pk] = r.bool()
            elif ptag == 1:
                params[pk] = r.i64()
            elif ptag == 2:
                params[pk] = r.text()
            else:
                raise ValueError(f"Unknown param tag {ptag}")
        gates.append(CircuitGate(gate_id=gid, op=op, inputs=g_ins, output=g_out, params=params))
    qcfg = QuantConfig(frac_bits=frac_bits, table_bits=table_bits, field=field)
    return ZKCircuit(
        input_wires=inputs,
        weight_wires=weights,
        output_wires=outputs,
        gates=gates,
        quant_config=qcfg,
    )


def _write_gkr_into(w: _BinWriter, proof: GKRCircuitProof) -> None:
    is_fp4 = proof.challenge_field == "fp4"
    w.raw_bytes(proof.circuit_hash)
    w.bool(is_fp4)
    w.bool(proof.batched_pcs)
    w.bool(proof.zk_blinding)

    w.u32(len(proof.wire_commitments))
    for k in sorted(proof.wire_commitments.keys()):
        w.text(k)
        _write_ml_commitment(w, proof.wire_commitments[k])

    w.u32(len(proof.wire_orig_shapes))
    for k in sorted(proof.wire_orig_shapes.keys()):
        w.text(k)
        w.shape(proof.wire_orig_shapes[k])
        w.shape(proof.wire_padded_shapes[k])

    w.u32(len(proof.public_outputs_field))
    for k in sorted(proof.public_outputs_field.keys()):
        w.text(k)
        vals = proof.public_outputs_field[k]
        w.u32(len(vals))
        for v in vals:
            w.fe(v)

    w.u32(len(proof.phase1_packed_commitments))
    for k_c in sorted(proof.phase1_packed_commitments.keys()):
        w.u8(k_c)
        _write_packed_commitment(w, proof.phase1_packed_commitments[k_c])

    w.u32(len(proof.phase2_packed_commitments))
    for k_c in sorted(proof.phase2_packed_commitments.keys()):
        w.u8(k_c)
        _write_packed_commitment(w, proof.phase2_packed_commitments[k_c])

    w.u32(len(proof.deferred_logup_proofs))
    for l_key in sorted(proof.deferred_logup_proofs.keys()):
        w.text(l_key)
        _write_deferred_logup(w, proof.deferred_logup_proofs[l_key], is_fp4)

    w.u32(len(proof.batched_openings))
    for k_c in sorted(proof.batched_openings.keys()):
        w.u8(k_c)
        _write_batched_opening(w, proof.batched_openings[k_c])

    w.u32(len(proof.gate_proofs))
    for gp in proof.gate_proofs:
        w.u32(gp.gate_id)
        w.text(gp.op)
        w.eval_list(gp.challenge_point, is_fp4)
        w.eval_val(gp.claimed_output_eval, is_fp4)

        w.u16(len(gp.claimed_input_evals))
        for k in sorted(gp.claimed_input_evals.keys()):
            w.text(k)
            w.eval_val(gp.claimed_input_evals[k], is_fp4)

        w.eval_list(gp.extra_claim_evals, is_fp4)
        w.bool(gp.unused_claimed_eval is not None)
        if gp.unused_claimed_eval is not None:
            w.eval_val(gp.unused_claimed_eval, is_fp4)

        w.bool(gp.matmul_proof is not None)
        if gp.matmul_proof is not None:
            mm = gp.matmul_proof
            w.eval_list(mm.r_i, is_fp4)
            w.eval_list(mm.r_j, is_fp4)
            w.eval_list(mm.r_k, is_fp4)
            w.eval_val(mm.claimed_c_eval, is_fp4)
            _write_sc2(w, mm.sumcheck_proof)
            w.eval_val(mm.a_eval, is_fp4)
            w.eval_val(mm.b_eval, is_fp4)
            w.u32(mm.padded_shapes[0])
            w.u32(mm.padded_shapes[1])
            w.u32(mm.padded_shapes[2])

        w.bool(gp.hadamard_proof is not None)
        if gp.hadamard_proof is not None:
            _write_sc3(w, gp.hadamard_proof)

        w.u16(len(gp.deferred_logup_keys))
        for dk in sorted(gp.deferred_logup_keys.keys()):
            w.text(dk)
            w.text(gp.deferred_logup_keys[dk])

        w.bool(gp.rem_eval_at_r is not None)
        if gp.rem_eval_at_r is not None:
            w.eval_val(gp.rem_eval_at_r, is_fp4)

        # Unbatched fields
        w.u16(len(gp.claim_openings))
        for op in gp.claim_openings:
            _write_ml_opening(w, op)
        w.u16(len(gp.wire_openings))
        for wk in sorted(gp.wire_openings.keys()):
            w.text(wk)
            _write_ml_opening(w, gp.wire_openings[wk])
        w.bool(gp.activation_proof is not None)
        if gp.activation_proof is not None:
            ap = gp.activation_proof
            w.text(ap.activation_kind)
            w.u32(ap.num_elements)
            w.u32(ap.padded_size)
            _write_sparse_mults(w, ap.nonzero_multiplicities)
            _write_ml_commitment(w, ap.h_commitment)
            w.eval_val(ap.witness_sum, False)
            _write_sc3(w, ap.reciprocal_sumcheck)
            _write_ml_opening(w, ap.h_opening_at_sc)
            _write_ml_opening(w, ap.h_opening_at_half)
            w.eval_val(ap.x_eval_at_sc, False)
            w.eval_val(ap.y_eval_at_sc, False)
            w.eval_list(ap.sc_point, False)
        w.bool(gp.remainder_commitment is not None)
        if gp.remainder_commitment is not None:
            _write_ml_commitment(w, gp.remainder_commitment)
        w.bool(gp.rem_range_proof is not None)
        if gp.rem_range_proof is not None:
            _write_range_proof(w, gp.rem_range_proof)
        w.bool(gp.y_range_proof is not None)
        if gp.y_range_proof is not None:
            _write_range_proof(w, gp.y_range_proof)

    w.u32(len(proof.leaf_wire_openings))
    for wk in sorted(proof.leaf_wire_openings.keys()):
        w.text(wk)
        ops = proof.leaf_wire_openings[wk]
        w.u16(len(ops))
        for op in ops:
            _write_ml_opening(w, op)

    w.u16(proof.blowup_factor)
    w.u8(proof.pow_bits)
    w.bool(proof.private_outputs)
    w.u16(len(proof.private_output_evals))
    for wk in sorted(proof.private_output_evals.keys()):
        w.text(wk)
        w.eval_val(proof.private_output_evals[wk], is_fp4)


def _write_range_proof(w: _BinWriter, rp: LogUpRangeProof) -> None:
    w.i64(rp.low)
    w.i64(rp.high)
    w.u32(rp.padded_size)
    _write_sparse_mults(w, rp.nonzero_multiplicities)
    _write_ml_commitment(w, rp.h_commitment)
    w.eval_val(rp.witness_sum, False)
    _write_sc3(w, rp.reciprocal_sumcheck)
    _write_ml_opening(w, rp.h_opening_at_sc)
    _write_ml_opening(w, rp.h_opening_at_half)
    w.eval_val(rp.v_eval_at_sc, False)
    w.eval_list(rp.sc_point, False)


def _read_range_proof(r: _BinReader, wire_version: int = 4) -> LogUpRangeProof:
    low = r.i64()
    high = r.i64()
    pad_sz = r.u32()
    mults = _read_sparse_mults(r)
    h_comm = _read_ml_commitment(r)
    w_sum = r.eval_val(False)
    sc3 = _read_sc3(r)
    h_sc = _read_ml_opening(r, wire_version=wire_version)
    h_half = _read_ml_opening(r, wire_version=wire_version)
    v_sc = r.eval_val(False)
    sc_pt = r.eval_list(False)
    return LogUpRangeProof(
        low=low,
        high=high,
        padded_size=pad_sz,
        nonzero_multiplicities=mults,
        h_commitment=h_comm,
        witness_sum=w_sum,
        reciprocal_sumcheck=sc3,
        h_opening_at_sc=h_sc,
        h_opening_at_half=h_half,
        v_eval_at_sc=v_sc,
        sc_point=sc_pt,
    )


def _read_gkr_from(r: _BinReader, wire_version: int = 4) -> GKRCircuitProof:
    c_hash = r.raw_bytes()
    is_fp4 = r.bool()
    batched_pcs = r.bool()
    zk_blinding = r.bool()

    n_wc = r.u32()
    wire_commitments = {r.text(): _read_ml_commitment(r) for _ in range(n_wc)}

    n_sh = r.u32()
    orig_shapes: dict[str, tuple[int, ...]] = {}
    pad_shapes: dict[str, tuple[int, ...]] = {}
    for _ in range(n_sh):
        wk = r.text()
        orig_shapes[wk] = r.shape()
        pad_shapes[wk] = r.shape()

    n_po = r.u32()
    pub_outs: dict[str, list[int]] = {}
    for _ in range(n_po):
        ok = r.text()
        nv = r.u32()
        pub_outs[ok] = [r.fe() for _ in range(nv)]

    n_p1 = r.u32()
    p1_comms = {r.u8(): _read_packed_commitment(r) for _ in range(n_p1)}

    n_p2 = r.u32()
    p2_comms = {r.u8(): _read_packed_commitment(r) for _ in range(n_p2)}

    n_dlp = r.u32()
    dlps = {r.text(): _read_deferred_logup(r, is_fp4) for _ in range(n_dlp)}

    n_bo = r.u32()
    batch_ops = {r.u8(): _read_batched_opening(r, wire_version=wire_version) for _ in range(n_bo)}

    n_gp = r.u32()
    gate_proofs: list[GateProof] = []
    for _ in range(n_gp):
        gid = r.u32()
        op = r.text()
        c_pt = r.eval_list(is_fp4)
        out_ev = r.eval_val(is_fp4)
        ni = r.u16()
        in_evs = {r.text(): r.eval_val(is_fp4) for _ in range(ni)}
        extra_evs = r.eval_list(is_fp4)
        unused_ev = r.eval_val(is_fp4) if r.bool() else None

        mm_prf = None
        if r.bool():
            ri = r.eval_list(is_fp4)
            rj = r.eval_list(is_fp4)
            rk = r.eval_list(is_fp4)
            ce = r.eval_val(is_fp4)
            sc2 = _read_sc2(r)
            ae = r.eval_val(is_fp4)
            be = r.eval_val(is_fp4)
            ps = (r.u32(), r.u32(), r.u32())
            mm_prf = MatMulSumcheckProof(
                r_i=ri,
                r_j=rj,
                r_k=rk,
                claimed_c_eval=ce,
                sumcheck_proof=sc2,
                a_eval=ae,
                b_eval=be,
                padded_shapes=ps,
            )

        had_prf = _read_sc3(r) if r.bool() else None
        nd = r.u16()
        d_keys = {r.text(): r.text() for _ in range(nd)}
        rem_r = r.eval_val(is_fp4) if r.bool() else None

        n_co = r.u16()
        c_ops = [_read_ml_opening(r, wire_version=wire_version) for _ in range(n_co)]
        n_wo = r.u16()
        w_ops = {r.text(): _read_ml_opening(r, wire_version=wire_version) for _ in range(n_wo)}

        act_prf = None
        if r.bool():
            a_kind = r.text()
            a_ne = r.u32()
            a_ps = r.u32()
            a_mults = _read_sparse_mults(r)
            a_hc = _read_ml_commitment(r)
            a_ws = r.eval_val(False)
            a_sc = _read_sc3(r)
            a_hsc = _read_ml_opening(r, wire_version=wire_version)
            a_hh = _read_ml_opening(r, wire_version=wire_version)
            a_x = r.eval_val(False)
            a_y = r.eval_val(False)
            a_pt = r.eval_list(False)
            act_prf = LogUpActivationProof(
                activation_kind=a_kind,
                num_elements=a_ne,
                padded_size=a_ps,
                nonzero_multiplicities=a_mults,
                h_commitment=a_hc,
                witness_sum=a_ws,
                reciprocal_sumcheck=a_sc,
                h_opening_at_sc=a_hsc,
                h_opening_at_half=a_hh,
                x_eval_at_sc=a_x,
                y_eval_at_sc=a_y,
                sc_point=a_pt,
            )

        rem_comm = _read_ml_commitment(r) if r.bool() else None
        rem_rp = _read_range_proof(r, wire_version=wire_version) if r.bool() else None
        y_rp = _read_range_proof(r, wire_version=wire_version) if r.bool() else None
        gate_proofs.append(
            GateProof(
                gate_id=gid,
                op=op,
                challenge_point=c_pt,
                claimed_output_eval=out_ev,
                claimed_input_evals=in_evs,
                extra_claim_evals=extra_evs,
                unused_claimed_eval=unused_ev,
                matmul_proof=mm_prf,
                hadamard_proof=had_prf,
                activation_proof=act_prf,
                remainder_commitment=rem_comm,
                rem_range_proof=rem_rp,
                y_range_proof=y_rp,
                claim_openings=c_ops,
                wire_openings=w_ops,
                deferred_logup_keys=d_keys,
                rem_eval_at_r=rem_r,
            )
        )

    n_lo = r.u32()
    leaf_ops = {
        r.text(): [_read_ml_opening(r, wire_version=wire_version) for _ in range(r.u16())]
        for _ in range(n_lo)
    }

    if wire_version >= 4:
        blowup_factor = r.u16()
        pow_bits = r.u8()
        private_outputs = r.bool()
        n_po_ev = r.u16()
        private_output_evals = {r.text(): r.eval_val(is_fp4) for _ in range(n_po_ev)}
    else:
        blowup_factor = 4
        pow_bits = 0
        private_outputs = False
        private_output_evals = {}

    return GKRCircuitProof(
        circuit_hash=c_hash,
        wire_commitments=wire_commitments,
        wire_padded_shapes=pad_shapes,
        wire_orig_shapes=orig_shapes,
        gate_proofs=gate_proofs,
        public_outputs_field=pub_outs,
        leaf_wire_openings=leaf_ops,
        challenge_field="fp4" if is_fp4 else "fp",
        batched_pcs=batched_pcs,
        zk_blinding=zk_blinding,
        phase1_packed_commitments=p1_comms,
        phase2_packed_commitments=p2_comms,
        deferred_logup_proofs=dlps,
        batched_openings=batch_ops,
        blowup_factor=blowup_factor,
        pow_bits=pow_bits,
        private_outputs=private_outputs,
        private_output_evals=private_output_evals,
    )


def serialize_gkr_proof(
    proof: GKRCircuitProof, modulus: int = BABYBEAR.modulus
) -> bytes:
    """Serialize a `GKRCircuitProof` into compact deterministic binary wire bytes."""
    w = _BinWriter(modulus=modulus)
    w.buf.extend(_WIRE_MAGIC_PROOF)
    w.u64(modulus)
    _write_gkr_into(w, proof)
    return bytes(w.buf)


def deserialize_gkr_proof(data: bytes) -> GKRCircuitProof:
    """Deserialize a binary `GKRCircuitProof` with strict magic & bounds checking."""
    if len(data) < 14 or data[:6] not in (_WIRE_MAGIC_PROOF, _WIRE_MAGIC_PROOF_V3):
        raise ValueError("Invalid zkjax GKR proof wire header.")
    wire_version = 4 if data[:6] == _WIRE_MAGIC_PROOF else 3
    r = _BinReader(data[6:])
    modulus = r.u64()
    r.modulus = modulus
    r.small = modulus < (1 << 32)
    prf = _read_gkr_from(r, wire_version=wire_version)
    if r.pos != len(r.mv):
        raise ValueError("Trailing bytes detected after deserializing GKR proof.")
    return prf


def serialize_model_commitment(comm: Any) -> bytes:
    """Serialize a `ModelCommitment` (root, traced `ZKCircuit`, weight commitments)."""
    modulus = comm.quant_config.field.modulus
    w = _BinWriter(modulus=modulus)
    w.buf.extend(_WIRE_MAGIC_MODEL)
    w.text(comm.model_root)
    w.u64(comm.num_parameters)
    _write_circuit_into(w, comm.circuit)
    w.u32(len(comm.weight_commitments))
    for k in sorted(comm.weight_commitments.keys()):
        w.text(k)
        _write_ml_commitment(w, comm.weight_commitments[k])
    return bytes(w.buf)


def deserialize_model_commitment(data: bytes) -> Any:
    """Deserialize a binary `ModelCommitment`."""
    from zkjax.transparent_ai import ModelCommitment

    if len(data) < 10 or data[:6] != _WIRE_MAGIC_MODEL:
        raise ValueError("Invalid zkjax ModelCommitment wire header.")
    r = _BinReader(data[6:])
    root = r.text()
    n_params = r.u64()
    circuit = _read_circuit_from(r)
    n_wc = r.u32()
    w_comms = {r.text(): _read_ml_commitment(r) for _ in range(n_wc)}
    if r.pos != len(r.mv):
        raise ValueError("Trailing bytes after ModelCommitment.")
    return ModelCommitment(
        model_root=root,
        circuit=circuit,
        weight_commitments=w_comms,
        quant_config=circuit.quant_config,
        num_parameters=n_params,
    )


def serialize_receipt(receipt: Any) -> bytes:
    """Serialize a full `ZKReceipt` into compact standalone wire bytes."""
    modulus = receipt.model_commitment.quant_config.field.modulus
    w = _BinWriter(modulus=modulus)
    w.buf.extend(_WIRE_MAGIC_RECEIPT)
    mc_bytes = serialize_model_commitment(receipt.model_commitment)
    w.raw_bytes(mc_bytes)
    w.text(receipt.privacy_mode)
    w.f64(receipt.prove_time_ms)
    _write_gkr_into(w, receipt.gkr_proof)

    w.u16(len(receipt.dequantized_outputs))
    for arr in receipt.dequantized_outputs:
        np_arr = np.asarray(arr)
        w.text(np_arr.dtype.str)
        w.shape(tuple(np_arr.shape))
        w.raw_bytes(np_arr.tobytes())

    w.u16(len(receipt.input_commitments))
    for ik in sorted(receipt.input_commitments.keys()):
        w.text(ik)
        _write_ml_commitment(w, receipt.input_commitments[ik])

    has_pub = receipt.public_inputs_quantized is not None
    w.bool(has_pub)
    if has_pub and receipt.public_inputs_quantized is not None:
        w.u16(len(receipt.public_inputs_quantized))
        for pk in sorted(receipt.public_inputs_quantized.keys()):
            arr = np.asarray(receipt.public_inputs_quantized[pk], dtype=np.int64)
            w.text(pk)
            w.shape(tuple(arr.shape))
            flat = arr.reshape(-1)
            w.u32(len(flat))
            for x in flat:
                w.fe(int(x))
    return bytes(w.buf)


def deserialize_receipt(data: bytes) -> Any:
    """Deserialize a standalone `ZKReceipt` from binary wire bytes."""
    from zkjax.transparent_ai import ZKReceipt

    if len(data) < 10 or data[:6] not in (_WIRE_MAGIC_RECEIPT, _WIRE_MAGIC_RECEIPT_V3):
        raise ValueError("Invalid zkjax ZKReceipt wire header.")
    wire_version = 4 if data[:6] == _WIRE_MAGIC_RECEIPT else 3
    r = _BinReader(data[6:])
    mc_bytes = r.raw_bytes()
    mc = deserialize_model_commitment(mc_bytes)
    modulus = mc.quant_config.field.modulus
    r.modulus = modulus
    r.small = modulus < (1 << 32)

    privacy_mode = r.text()
    prove_time_ms = r.f64()
    gkr_proof = _read_gkr_from(r, wire_version=wire_version)

    n_dq = r.u16()
    dq_outs: list[np.ndarray] = []
    for _ in range(n_dq):
        dt = np.dtype(r.text())
        sh = r.shape()
        raw = r.raw_bytes()
        expected_bytes = int(np.prod(sh)) * dt.itemsize
        if len(raw) != expected_bytes:
            raise ValueError("Corrupted dequantized output array length.")
        dq_outs.append(np.frombuffer(raw, dtype=dt).reshape(sh).copy())

    n_ic = r.u16()
    in_comms = {r.text(): _read_ml_commitment(r) for _ in range(n_ic)}

    pub_in: dict[str, Any] | None = None
    if r.bool():
        n_pi = r.u16()
        pub_in = {}
        for _ in range(n_pi):
            pk = r.text()
            sh = r.shape()
            nf = r.u32()
            vals = [r.fe() for _ in range(nf)]
            pub_in[pk] = jnp.asarray(vals, dtype=jnp.int64).reshape(sh)

    if r.pos != len(r.mv):
        raise ValueError("Trailing bytes after ZKReceipt.")
    return ZKReceipt(
        model_commitment=mc,
        privacy_mode=privacy_mode,
        gkr_proof=gkr_proof,
        dequantized_outputs=dq_outs,
        input_commitments=in_comms,
        public_inputs_quantized=pub_in,
        prove_time_ms=prove_time_ms,
    )


def serialize_pipeline_commitment(comm: Any) -> bytes:
    """Serialize a `PipelineCommitment` into standalone binary wire bytes."""
    modulus = comm.quant_config.field.modulus
    w = _BinWriter(modulus=modulus)
    w.buf.extend(_WIRE_MAGIC_PIPELINE_COMMIT)
    w.text(comm.pipeline_root)
    w.u64(comm.total_parameters)
    w.text(comm.quant_config.field.name)
    w.u64(modulus)
    w.u8(comm.quant_config.frac_bits)
    w.u8(comm.quant_config.table_bits)
    w.bool(comm.security_profile is not None)
    if comm.security_profile is not None:
        w.text(comm.security_profile)
    w.u16(len(comm.stage_names))
    for s_name, s_comm in zip(comm.stage_names, comm.stage_commitments):
        w.text(s_name)
        w.raw_bytes(serialize_model_commitment(s_comm))
    return bytes(w.buf)


def deserialize_pipeline_commitment(data: bytes) -> Any:
    """Deserialize a `PipelineCommitment` from binary wire bytes."""
    from zkjax.pipeline import PipelineCommitment

    if len(data) < 10 or data[:6] != _WIRE_MAGIC_PIPELINE_COMMIT:
        raise ValueError("Invalid zkjax PipelineCommitment wire header.")
    r = _BinReader(data[6:])
    p_root = r.text()
    tot_params = r.u64()
    fname = r.text()
    fmod = r.u64()
    field = _field_from_spec(fname, fmod)
    frac_bits = r.u8()
    table_bits = r.u8()
    qcfg = QuantConfig(frac_bits=frac_bits, table_bits=table_bits, field=field)
    sec_prof = r.text() if r.bool() else None
    n_stages = r.u16()
    s_names: list[str] = []
    s_comms: list[Any] = []
    for _ in range(n_stages):
        s_names.append(r.text())
        s_comms.append(deserialize_model_commitment(r.raw_bytes()))
    if r.pos != len(r.mv):
        raise ValueError("Trailing bytes after PipelineCommitment.")
    return PipelineCommitment(
        pipeline_root=p_root,
        stage_names=s_names,
        stage_commitments=s_comms,
        quant_config=qcfg,
        total_parameters=tot_params,
        security_profile=sec_prof,
    )


def serialize_chained_receipt(receipt: Any) -> bytes:
    """Serialize a `ChainedZKReceipt` into standalone binary wire bytes."""
    modulus = receipt.pipeline_commitment.quant_config.field.modulus
    w = _BinWriter(modulus=modulus)
    w.buf.extend(_WIRE_MAGIC_CHAINED_RECEIPT)
    w.raw_bytes(serialize_pipeline_commitment(receipt.pipeline_commitment))
    w.text(receipt.boundary_mode)
    w.text(receipt.privacy_mode)
    w.f64(receipt.total_prove_time_ms)
    w.u16(len(receipt.stage_receipts))
    for sr, tm in zip(receipt.stage_receipts, receipt.stage_prove_times_ms):
        w.f64(tm)
        w.raw_bytes(serialize_receipt(sr))
    w.u16(len(receipt.final_outputs))
    for arr in receipt.final_outputs:
        np_arr = np.asarray(arr)
        w.text(np_arr.dtype.str)
        w.shape(tuple(np_arr.shape))
        w.raw_bytes(np_arr.tobytes())
    return bytes(w.buf)


def deserialize_chained_receipt(data: bytes) -> Any:
    """Deserialize a `ChainedZKReceipt` from binary wire bytes."""
    from zkjax.pipeline import ChainedZKReceipt

    if len(data) < 10 or data[:6] != _WIRE_MAGIC_CHAINED_RECEIPT:
        raise ValueError("Invalid zkjax ChainedZKReceipt wire header.")
    r = _BinReader(data[6:])
    p_comm = deserialize_pipeline_commitment(r.raw_bytes())
    b_mode = r.text()
    priv_mode = r.text()
    tot_ms = r.f64()
    n_stages = r.u16()
    s_recs: list[Any] = []
    s_times: list[float] = []
    for _ in range(n_stages):
        s_times.append(r.f64())
        s_recs.append(deserialize_receipt(r.raw_bytes()))
    n_outs = r.u16()
    final_outs: list[np.ndarray] = []
    for _ in range(n_outs):
        dt = np.dtype(r.text())
        sh = r.shape()
        raw = r.raw_bytes()
        expected_bytes = int(np.prod(sh)) * dt.itemsize
        if len(raw) != expected_bytes:
            raise ValueError("Corrupted final output array length in ChainedZKReceipt.")
        final_outs.append(np.frombuffer(raw, dtype=dt).reshape(sh).copy())
    if r.pos != len(r.mv):
        raise ValueError("Trailing bytes after ChainedZKReceipt.")
    return ChainedZKReceipt(
        pipeline_commitment=p_comm,
        stage_receipts=s_recs,
        boundary_mode=b_mode,
        privacy_mode=priv_mode,
        final_outputs=final_outs,
        stage_prove_times_ms=s_times,
        total_prove_time_ms=tot_ms,
    )


def serialize_audit_bundle(bundle: Any) -> bytes:
    """Serialize an `AuditBundle` into portable binary wire bytes."""
    modulus = (
        bundle.cases[0].receipt.model_commitment.quant_config.field.modulus
        if bundle.cases
        else BABYBEAR.modulus
    )
    w = _BinWriter(modulus=modulus)
    w.buf.extend(_WIRE_MAGIC_AUDIT_BUNDLE)
    w.text(bundle.audit_id)
    w.text(bundle.model_root)
    w.text(bundle.policy_name)
    w.f64(bundle.threshold)
    w.text(bundle.comparator)
    w.u32(bundle.pass_count)
    w.u32(bundle.total_cases)
    w.bool(bundle.passed_all)
    w.text(bundle.bundle_digest)
    w.u32(len(bundle.cases))
    for c in bundle.cases:
        w.text(c.case_id)
        w.text(c.prompt_sha256)
        w.f64(c.output_score)
        w.bool(c.passed)
        w.raw_bytes(serialize_receipt(c.receipt))
    return bytes(w.buf)


def deserialize_audit_bundle(data: bytes) -> Any:
    """Deserialize an `AuditBundle` from binary wire bytes."""
    from zkjax.audit import AuditBundle, AuditCaseResult

    if len(data) < 10 or data[:6] != _WIRE_MAGIC_AUDIT_BUNDLE:
        raise ValueError("Invalid zkjax AuditBundle wire header.")
    r = _BinReader(data[6:])
    audit_id = r.text()
    model_root = r.text()
    policy_name = r.text()
    threshold = r.f64()
    comparator = r.text()
    pass_count = r.u32()
    total_cases = r.u32()
    passed_all = r.bool()
    bundle_digest = r.text()
    n_cases = r.u32()
    cases: list[AuditCaseResult] = []
    for _ in range(n_cases):
        cid = r.text()
        psha = r.text()
        score = r.f64()
        passed = r.bool()
        rec = deserialize_receipt(r.raw_bytes())
        cases.append(
            AuditCaseResult(
                case_id=cid,
                prompt_sha256=psha,
                receipt=rec,
                output_score=score,
                passed=passed,
            )
        )
    if r.pos != len(r.mv):
        raise ValueError("Trailing bytes after AuditBundle.")
    return AuditBundle(
        audit_id=audit_id,
        model_root=model_root,
        policy_name=policy_name,
        threshold=threshold,
        comparator=comparator,
        pass_count=pass_count,
        total_cases=total_cases,
        passed_all=passed_all,
        cases=cases,
        bundle_digest=bundle_digest,
    )


def inspect_wire_bytes(data: bytes) -> dict[str, Any]:
    """Inspect any `zkjax` wire artifact and return structured metadata."""
    if len(data) < 6:
        raise ValueError("Payload too short to be a zkjax binary artifact.")
    magic = data[:6]
    if magic == _WIRE_MAGIC_MODEL:
        mc = deserialize_model_commitment(data)
        return {
            "artifact_type": "ModelCommitment",
            "wire_version": 3,
            "size_bytes": len(data),
            "model_root": mc.model_root,
            "num_parameters": mc.num_parameters,
            "num_gates": len(mc.circuit.gates),
            "field": mc.quant_config.field.name,
        }
    if magic in (_WIRE_MAGIC_PROOF, _WIRE_MAGIC_PROOF_V3):
        prf = deserialize_gkr_proof(data)
        return {
            "artifact_type": "GKRCircuitProof",
            "wire_version": 4 if magic == _WIRE_MAGIC_PROOF else 3,
            "size_bytes": len(data),
            "circuit_hash": prf.circuit_hash.hex(),
            "num_gates": len(prf.gate_proofs),
            "challenge_field": prf.challenge_field,
            "blowup_factor": prf.blowup_factor,
            "pow_bits": prf.pow_bits,
            "zk_blinding": prf.zk_blinding,
            "private_outputs": prf.private_outputs,
        }
    if magic in (_WIRE_MAGIC_RECEIPT, _WIRE_MAGIC_RECEIPT_V3):
        rec = deserialize_receipt(data)
        return {
            "artifact_type": "ZKReceipt",
            "wire_version": 4 if magic == _WIRE_MAGIC_RECEIPT else 3,
            "size_bytes": len(data),
            "model_root": rec.model_commitment.model_root,
            "num_parameters": rec.model_commitment.num_parameters,
            "num_gates": len(rec.model_commitment.circuit.gates),
            "privacy_mode": rec.privacy_mode,
            "challenge_field": rec.gkr_proof.challenge_field,
            "blowup_factor": rec.gkr_proof.blowup_factor,
            "pow_bits": rec.gkr_proof.pow_bits,
            "zk_blinding": rec.gkr_proof.zk_blinding,
            "private_outputs": rec.gkr_proof.private_outputs,
            "prove_time_ms": round(rec.prove_time_ms, 2),
        }
    if magic == _WIRE_MAGIC_PIPELINE_COMMIT:
        pc = deserialize_pipeline_commitment(data)
        return {
            "artifact_type": "PipelineCommitment",
            "wire_version": 4,
            "size_bytes": len(data),
            "pipeline_root": pc.pipeline_root,
            "stage_names": pc.stage_names,
            "total_parameters": pc.total_parameters,
            "security_profile": pc.security_profile,
        }
    if magic == _WIRE_MAGIC_CHAINED_RECEIPT:
        cr = deserialize_chained_receipt(data)
        return {
            "artifact_type": "ChainedZKReceipt",
            "wire_version": 4,
            "size_bytes": len(data),
            "pipeline_root": cr.pipeline_commitment.pipeline_root,
            "stage_names": cr.pipeline_commitment.stage_names,
            "num_stages": len(cr.stage_receipts),
            "boundary_mode": cr.boundary_mode,
            "privacy_mode": cr.privacy_mode,
            "total_prove_time_ms": round(cr.total_prove_time_ms, 2),
        }
    if magic == _WIRE_MAGIC_AUDIT_BUNDLE:
        ab = deserialize_audit_bundle(data)
        return {
            "artifact_type": "AuditBundle",
            "wire_version": 4,
            "size_bytes": len(data),
            "audit_id": ab.audit_id,
            "model_root": ab.model_root,
            "policy_name": ab.policy_name,
            "comparator": ab.comparator,
            "threshold": ab.threshold,
            "pass_count": ab.pass_count,
            "total_cases": ab.total_cases,
            "passed_all": ab.passed_all,
            "bundle_digest": ab.bundle_digest,
        }
    raise ValueError(f"Unrecognized zkjax wire magic header: {magic!r}")
