"""Tests for Pallas finite-field, NTT, Sumcheck, and Poseidon2 kernels."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from zkjax.field import BABYBEAR, MERSENNE31, QuadraticExtensionField
from zkjax.pallas_kernels import (
    evaluate_mle,
    pallas_coset_lde,
    pallas_field_add,
    pallas_field_fma,
    pallas_field_mul,
    pallas_field_sub,
    pallas_intt,
    pallas_matmul_mod,
    pallas_mle_fold,
    pallas_ntt,
    pallas_poseidon2_compress,
    pallas_poseidon2_permute,
    pallas_sumcheck_deg2_round,
    pallas_sumcheck_deg3_round,
)
from zkjax.pcs.merkle import MerkleTree, verify_merkle_opening


def test_prime_fields_and_extension() -> None:
    for field in (BABYBEAR, MERSENNE31):
        a = jnp.array([0, 1, field.modulus - 1, 123456789], dtype=jnp.int64)
        b = jnp.array([5, field.modulus - 1, 2, 987654321], dtype=jnp.int64)
        s = field.add(a, b)
        d = field.sub(s, b)
        assert jnp.array_equal(d, a)

        prod = field.mul(a[1:], b[1:])
        inv_b = field.inv(b[1:])
        recovered = field.mul(prod, inv_b)
        assert jnp.array_equal(recovered, a[1:])

    ext = QuadraticExtensionField(BABYBEAR)
    x = jnp.array([[12345, 67890], [999999, 42]], dtype=jnp.int64)
    x_inv = ext.inv(x)
    one = ext.mul(x, x_inv)
    expected_one = jnp.array([[1, 0], [1, 0]], dtype=jnp.int64)
    assert jnp.array_equal(one, expected_one)


def test_pallas_field_binops_and_fma() -> None:
    rng = np.random.default_rng(42)
    a = jnp.asarray(rng.integers(0, BABYBEAR.modulus, size=(67,)), dtype=jnp.int64)
    b = jnp.asarray(rng.integers(0, BABYBEAR.modulus, size=(67,)), dtype=jnp.int64)
    c = jnp.asarray(rng.integers(0, BABYBEAR.modulus, size=(67,)), dtype=jnp.int64)

    add_res = pallas_field_add(a, b, field=BABYBEAR)
    sub_res = pallas_field_sub(add_res, b, field=BABYBEAR)
    assert jnp.array_equal(sub_res, a)

    mul_res = pallas_field_mul(a, b, field=BABYBEAR)
    assert jnp.array_equal(mul_res, BABYBEAR.mul(a, b))

    fma_res = pallas_field_fma(a, b, c, field=BABYBEAR)
    assert jnp.array_equal(fma_res, BABYBEAR.add(BABYBEAR.mul(a, b), c))


def test_pallas_matmul_mod() -> None:
    rng = np.random.default_rng(7)
    a_np = rng.integers(0, BABYBEAR.modulus, size=(10, 14), dtype=np.int64)
    b_np = rng.integers(0, BABYBEAR.modulus, size=(14, 9), dtype=np.int64)

    # Reference exact modular matmul
    expected = np.zeros((10, 9), dtype=np.int64)
    for i in range(10):
        for j in range(9):
            acc = 0
            for k in range(14):
                acc = (acc + int(a_np[i, k]) * int(b_np[k, j])) % BABYBEAR.modulus
            expected[i, j] = acc

    res = pallas_matmul_mod(jnp.asarray(a_np), jnp.asarray(b_np), field=BABYBEAR)
    assert np.array_equal(np.asarray(res), expected)


def test_pallas_ntt_intt_and_coset_lde() -> None:
    rng = np.random.default_rng(101)
    coeffs = jnp.asarray(rng.integers(0, BABYBEAR.modulus, size=(32,)), dtype=jnp.int64)

    evals = pallas_ntt(coeffs, field=BABYBEAR)
    # Check evaluation at omega^0 = 1 and omega^1
    omega = BABYBEAR.root_of_unity(32)
    assert int(evals[0]) == int(BABYBEAR.evaluate_univariate(coeffs, 1))
    assert int(evals[1]) == int(BABYBEAR.evaluate_univariate(coeffs, omega))

    recovered = pallas_intt(evals, field=BABYBEAR)
    assert jnp.array_equal(recovered, coeffs)

    lde_evals, lde_coeffs = pallas_coset_lde(evals, blowup_factor=4, from_evals=True, field=BABYBEAR)
    assert lde_evals.shape == (128,)
    assert jnp.array_equal(lde_coeffs, coeffs)
    # Check LDE at coset point g * omega_128^3
    omega_128 = BABYBEAR.root_of_unity(128)
    pt = (BABYBEAR.generator * pow(omega_128, 3, BABYBEAR.modulus)) % BABYBEAR.modulus
    assert int(lde_evals[3]) == int(BABYBEAR.evaluate_univariate(coeffs, pt))


def test_pallas_mle_fold_and_sumcheck_rounds() -> None:
    rng = np.random.default_rng(99)
    a = jnp.asarray(rng.integers(0, BABYBEAR.modulus, size=(32,)), dtype=jnp.int64)
    b = jnp.asarray(rng.integers(0, BABYBEAR.modulus, size=(32,)), dtype=jnp.int64)
    e = jnp.asarray(rng.integers(0, BABYBEAR.modulus, size=(32,)), dtype=jnp.int64)

    deg2 = pallas_sumcheck_deg2_round(a, b, field=BABYBEAR)
    total_ab = int(jnp.mod(jnp.sum(BABYBEAR.mul(a, b)), BABYBEAR.modulus))
    assert (int(deg2[0]) + int(deg2[1])) % BABYBEAR.modulus == total_ab

    deg3 = pallas_sumcheck_deg3_round(e, a, b, field=BABYBEAR)
    total_eab = int(jnp.mod(jnp.sum(BABYBEAR.mul(e, BABYBEAR.mul(a, b))), BABYBEAR.modulus))
    assert (int(deg3[0]) + int(deg3[1])) % BABYBEAR.modulus == total_eab

    folded = pallas_mle_fold(a, 12345, field=BABYBEAR)
    assert folded.shape == (16,)
    val = evaluate_mle(a, [1, 0, 1, 1, 0], field=BABYBEAR)
    idx = (1 << 4) | (0 << 3) | (1 << 2) | (1 << 1) | 0
    assert val == int(a[idx])


def test_pallas_poseidon2_and_merkle_tree() -> None:
    rng = np.random.default_rng(2026)
    leaves = jnp.asarray(rng.integers(0, BABYBEAR.modulus, size=(16, 3)), dtype=jnp.int64)
    tree = MerkleTree(leaves, field=BABYBEAR)

    for idx in (0, 5, 11, 15):
        opening = tree.open(idx)
        assert verify_merkle_opening(tree.root, opening, field=BABYBEAR)

    # Tamper with leaf value -> verification must fail
    bad_opening = tree.open(5)
    tampered_leaf = list(bad_opening.leaf_value)
    tampered_leaf[0] = (tampered_leaf[0] + 1) % BABYBEAR.modulus
    bad_opening_mod = type(bad_opening)(
        index=bad_opening.index,
        leaf_value=tampered_leaf,
        leaf_digest=bad_opening.leaf_digest,
        siblings=bad_opening.siblings,
    )
    assert not verify_merkle_opening(tree.root, bad_opening_mod, field=BABYBEAR)
