"""Cryptographic soundness, adversarial forgery, BaseFold, and Transformer tests."""

from __future__ import annotations

from dataclasses import replace
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import zkjax
from zkjax.fiat_shamir import FiatShamirTranscript
from zkjax.field import BABYBEAR, QuarticExtensionField
from zkjax.pallas_kernels import evaluate_mle, pallas_mobius_transform
from zkjax.pcs import (
    commit_multilinear,
    open_multilinear,
    verify_multilinear_opening,
)
from zkjax.proofs import (
    prove_range_lookup,
    select_committed_wires,
    verify_range_lookup,
)
from zkjax.quantization import QuantConfig


def test_quartic_extension_field_fp4() -> None:
    ext4 = QuarticExtensionField(BABYBEAR)
    rng = np.random.default_rng(124)
    a = jnp.asarray(rng.integers(1, BABYBEAR.modulus, size=(8, 4)), dtype=jnp.int64)
    b = jnp.asarray(rng.integers(1, BABYBEAR.modulus, size=(8, 4)), dtype=jnp.int64)
    c = jnp.asarray(rng.integers(1, BABYBEAR.modulus, size=(8, 4)), dtype=jnp.int64)

    # Distributivity: a * (b + c) == a * b + a * c
    lhs = ext4.mul(a, ext4.add(b, c))
    rhs = ext4.add(ext4.mul(a, b), ext4.mul(a, c))
    assert jnp.array_equal(lhs, rhs)

    # Multiplicative inverse: a * a^{-1} == (1, 0, 0, 0)
    a_inv = ext4.inv(a)
    prod = ext4.mul(a, a_inv)
    expected_one = jnp.broadcast_to(jnp.array([1, 0, 0, 0], dtype=jnp.int64), (8, 4))
    assert jnp.array_equal(prod, expected_one)


def test_pallas_mobius_zeta_and_basefold_binding() -> None:
    rng = np.random.default_rng(314)
    table = jnp.asarray(rng.integers(0, BABYBEAR.modulus, size=(64,)), dtype=jnp.int64)

    # Fast Mobius followed by Fast Zeta recovers exact hypercube evaluations
    coeffs = pallas_mobius_transform(table, field=BABYBEAR, inverse=False)
    recovered = pallas_mobius_transform(coeffs, field=BABYBEAR, inverse=True)
    assert jnp.array_equal(recovered, table)

    # Check monomial polynomial evaluation matches evaluate_mle at random challenge point
    point = [17, 29, 43, 101, 999, 123456]
    mle_val = evaluate_mle(table, point, field=BABYBEAR)

    monomial_sum = 0
    coeffs_np = np.asarray(coeffs, dtype=np.int64)
    for idx in range(64):
        term = int(coeffs_np[idx])
        for bit_pos in range(6):
            bit = (idx >> (5 - bit_pos)) & 1
            if bit:
                term = (term * point[bit_pos]) % BABYBEAR.modulus
        monomial_sum = (monomial_sum + term) % BABYBEAR.modulus
    assert monomial_sum == mle_val

    # Verify BaseFold unifies hypercube_root and fri_commitment.lde_root
    st1 = commit_multilinear(table, field=BABYBEAR)
    st2 = commit_multilinear(
        BABYBEAR.add(table, 1), field=BABYBEAR
    )
    assert st1.commitment.hypercube_root == st1.commitment.fri_commitment.lde_root

    tp_p = FiatShamirTranscript("bf-bind", field=BABYBEAR)
    prf1 = open_multilinear(st1, point, tp_p, num_queries=5, field=BABYBEAR)
    assert prf1.evaluation == mle_val

    # Attempt split-commitment forgery: pair st1's evaluation fold with st2's FRI root
    forged_comm = replace(st1.commitment, fri_commitment=st2.commitment.fri_commitment)
    tp_v = FiatShamirTranscript("bf-bind", field=BABYBEAR)
    assert not verify_multilinear_opening(
        forged_comm, prf1, tp_v, num_queries=5, field=BABYBEAR
    )


def test_merkle_salting_statistical_hiding() -> None:
    low_entropy_bias = jnp.array([0, 1, 0, 1], dtype=jnp.int64)
    st_unsalted = commit_multilinear(low_entropy_bias, field=BABYBEAR, zk_seed=None)
    st_salt_a = commit_multilinear(low_entropy_bias, field=BABYBEAR, zk_seed=1001)
    st_salt_b = commit_multilinear(low_entropy_bias, field=BABYBEAR, zk_seed=2002)

    assert st_salt_a.commitment.hypercube_root != st_unsalted.commitment.hypercube_root
    assert st_salt_a.commitment.hypercube_root != st_salt_b.commitment.hypercube_root

    pt = [42, 99]
    for seed_tag, st in (("a", st_salt_a), ("b", st_salt_b)):
        tp_p = FiatShamirTranscript(f"salt-{seed_tag}", field=BABYBEAR)
        prf = open_multilinear(st, pt, tp_p, num_queries=4, field=BABYBEAR)
        tp_v = FiatShamirTranscript(f"salt-{seed_tag}", field=BABYBEAR)
        assert verify_multilinear_opening(
            st.commitment, prf, tp_v, num_queries=4, field=BABYBEAR
        )


def test_euclidean_rescale_range_proof_and_forgery_rejection() -> None:
    qcfg = QuantConfig(frac_bits=6, table_bits=11)
    rem_low, rem_high = qcfg.remainder_bounds  # [-32, 31]
    assert (rem_low, rem_high) == (-32, 31)

    valid_rems = qcfg.field.to_field(jnp.array([-32, -1, 0, 15, 31, -12, 7, 0]))
    tp_p = FiatShamirTranscript("range-ok", field=BABYBEAR)
    r_prf = prove_range_lookup(valid_rems, rem_low, rem_high, tp_p, field=BABYBEAR)
    tp_v = FiatShamirTranscript("range-ok", field=BABYBEAR)
    assert verify_range_lookup(r_prf, rem_low, rem_high, tp_v, field=BABYBEAR)

    # Witness with remainder -96 (shifted by -S = -64, representing Y' = Y + 1 forgery) must fail!
    forged_rems = qcfg.field.to_field(jnp.array([-96, -1, 0, 15, 31, -12, 7, 0]))
    with pytest.raises(ValueError, match="outside"):
        prove_range_lookup(
            forged_rems,
            rem_low,
            rem_high,
            FiatShamirTranscript("range-bad", field=BABYBEAR),
            field=BABYBEAR,
        )

    # Even if an adversary proves a wider range [-128, 127], verifier expecting [-32, 31] rejects!
    tp_wide_p = FiatShamirTranscript("range-wide", field=BABYBEAR)
    wide_prf = prove_range_lookup(forged_rems, -128, 127, tp_wide_p, field=BABYBEAR)
    tp_wide_v = FiatShamirTranscript("range-wide", field=BABYBEAR)
    assert not verify_range_lookup(wide_prf, rem_low, rem_high, tp_wide_v, field=BABYBEAR)


def test_rmsnorm_layernorm_and_self_attention_non_pow2() -> None:
    """Verify RMSNorm, LayerNorm, and Self-Attention on non-power-of-2 sequence length (3, 4)."""

    @zkjax.verifiable(frac_bits=7, table_bits=12, privacy="weights_only")
    def attn_norm_net(params: dict[str, jax.Array], x: jax.Array) -> jax.Array:
        h = zkjax.nn.rmsnorm(x, params["rms_w"])
        q = jnp.matmul(h, params["wq"])
        k = jnp.matmul(h, params["wk"])
        v = jnp.matmul(h, params["wv"])
        attn = zkjax.nn.attention(q, k, v)
        return zkjax.nn.layernorm(x + attn, params["ln_w"], params["ln_b"])

    rng = np.random.default_rng(2027)
    params = {
        "rms_w": jnp.ones((4,), dtype=jnp.float32),
        "wq": jnp.asarray(rng.normal(0, 0.35, size=(4, 4)), dtype=jnp.float32),
        "wk": jnp.asarray(rng.normal(0, 0.35, size=(4, 4)), dtype=jnp.float32),
        "wv": jnp.asarray(rng.normal(0, 0.35, size=(4, 4)), dtype=jnp.float32),
        "ln_w": jnp.ones((4,), dtype=jnp.float32),
        "ln_b": jnp.zeros((4,), dtype=jnp.float32),
    }
    x = jnp.asarray(rng.normal(0, 0.5, size=(3, 4)), dtype=jnp.float32)

    zk_out, receipt = attn_norm_net.prove(params, x)
    float_out = attn_norm_net(params, x)
    assert np.allclose(np.asarray(zk_out), np.asarray(float_out), atol=0.15)

    report = attn_norm_net.verify(receipt, public_inputs=x)
    assert report.valid
    assert report.proof_size_bytes > 0
    assert report.soundness_bits_fp4 > 100.0


def test_end_to_end_verifiable_transformer_block_full_zk() -> None:
    """Verify full Pre-RMSNorm Transformer Encoder Block in `full_zk` privacy mode."""

    @zkjax.verifiable(frac_bits=7, table_bits=12, privacy="full_zk")
    def encoder_block(params: dict[str, jax.Array], x: jax.Array) -> jax.Array:
        return zkjax.nn.transformer_block(params, x)

    rng = np.random.default_rng(888)
    d_model = 4
    d_ff = 8
    params = {
        "rms1": jnp.ones((d_model,), dtype=jnp.float32),
        "wq": jnp.asarray(rng.normal(0, 0.3, size=(d_model, d_model)), dtype=jnp.float32),
        "wk": jnp.asarray(rng.normal(0, 0.3, size=(d_model, d_model)), dtype=jnp.float32),
        "wv": jnp.asarray(rng.normal(0, 0.3, size=(d_model, d_model)), dtype=jnp.float32),
        "wo": jnp.asarray(rng.normal(0, 0.3, size=(d_model, d_model)), dtype=jnp.float32),
        "rms2": jnp.ones((d_model,), dtype=jnp.float32),
        "w1": jnp.asarray(rng.normal(0, 0.3, size=(d_model, d_ff)), dtype=jnp.float32),
        "b1": jnp.zeros((d_ff,), dtype=jnp.float32),
        "w2": jnp.asarray(rng.normal(0, 0.3, size=(d_ff, d_model)), dtype=jnp.float32),
        "b2": jnp.zeros((d_model,), dtype=jnp.float32),
    }
    x = jnp.asarray(rng.normal(0, 0.5, size=(4, d_model)), dtype=jnp.float32)

    zk_out, receipt = encoder_block.prove(params, x)
    assert receipt.public_inputs_quantized is None  # Private input in full_zk!

    # Confirm GKR claim propagation eliminated commitments on transient matmul_raw / mul_raw / transpose / reduce_sum wires
    circuit = receipt.model_commitment.circuit
    committed = select_committed_wires(circuit)
    transient_ops = {"matmul", "mul", "transpose", "reduce_sum", "expand_col"}
    for g in circuit.gates:
        if g.op in transient_ops and g.output not in circuit.output_wires:
            assert g.output not in committed

    float_out = encoder_block(params, x)
    assert np.allclose(np.asarray(zk_out), np.asarray(float_out), atol=0.15)

    report = encoder_block.verify(receipt)
    assert report.valid
    assert report.num_gates_verified == len(circuit.gates)
