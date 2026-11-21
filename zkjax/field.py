"""Finite field arithmetic over ZK-friendly prime fields and tower extensions in JAX.

Supports:
- BabyBear (p = 15 * 2^27 + 1 = 2013265921): 31-bit two-adic prime field (2^27 roots of unity),
  ideal for Pallas NTT, BaseFold/FRI polynomial commitments, GKR, and Sumcheck.
- Mersenne31 (p = 2^31 - 1 = 2147483647): 31-bit Mersenne prime field with bitwise reduction.
- Goldilocks (p = 2^64 - 2^32 + 1): 64-bit two-adic prime field constant.
- Tower Extensions:
  - QuadraticExtensionField F_{p^2} = F_p[u] / (u^2 - 11) (~62-bit security)
  - QuarticExtensionField F_{p^4} = F_{p^2}[v] / (v^2 - u) (~124-bit security)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Union
import jax
import jax.numpy as jnp
import numpy as np

# Enable 64-bit precision in JAX so 31-bit field multiplications (up to 62 bits) are exact.
jax.config.update("jax_enable_x64", True)

ArrayLike = Union[jax.Array, np.ndarray, int]
FP4 = tuple[int, int, int, int]


@dataclass(frozen=True)
class PrimeField:
    """Specification and arithmetic operations for a prime field F_p."""

    name: str
    modulus: int
    generator: int
    two_adicity: int
    two_adic_generator: int

    @property
    def p(self) -> int:
        return self.modulus

    def zeros(self, shape: tuple[int, ...] | int) -> jax.Array:
        return jnp.zeros(shape, dtype=jnp.int64)

    def ones(self, shape: tuple[int, ...] | int) -> jax.Array:
        return jnp.ones(shape, dtype=jnp.int64)

    def to_field(self, x: ArrayLike) -> jax.Array:
        arr = jnp.asarray(x, dtype=jnp.int64)
        return jnp.mod(arr, self.modulus)

    def reduce(self, x: jax.Array) -> jax.Array:
        """Reduce int64 array modulo p into canonical [0, p-1]."""
        if self.modulus == 2147483647:  # Mersenne-31 fast bitwise reduction
            x = jnp.where(x < 0, (x % self.modulus + self.modulus) % self.modulus, x)
            lo = x & 0x7FFFFFFF
            hi = x >> 31
            s = lo + hi
            s = (s & 0x7FFFFFFF) + (s >> 31)
            return jnp.where(s >= self.modulus, s - self.modulus, s)
        return jnp.mod(x, self.modulus)

    def add(self, a: ArrayLike, b: ArrayLike) -> jax.Array:
        a_arr = jnp.asarray(a, dtype=jnp.int64)
        b_arr = jnp.asarray(b, dtype=jnp.int64)
        s = a_arr + b_arr
        return jnp.where(s >= self.modulus, s - self.modulus, jnp.mod(s, self.modulus))

    def sub(self, a: ArrayLike, b: ArrayLike) -> jax.Array:
        a_arr = jnp.asarray(a, dtype=jnp.int64)
        b_arr = jnp.asarray(b, dtype=jnp.int64)
        d = a_arr - b_arr
        return jnp.where(d < 0, d + self.modulus, jnp.mod(d, self.modulus))

    def neg(self, a: ArrayLike) -> jax.Array:
        a_arr = jnp.mod(jnp.asarray(a, dtype=jnp.int64), self.modulus)
        return jnp.where(a_arr == 0, 0, self.modulus - a_arr)

    def mul(self, a: ArrayLike, b: ArrayLike) -> jax.Array:
        a_arr = jnp.asarray(a, dtype=jnp.int64)
        b_arr = jnp.asarray(b, dtype=jnp.int64)
        return self.reduce(a_arr * b_arr)

    def pow(self, base: ArrayLike, exp: int) -> jax.Array:
        """Modular exponentiation base^exp mod p via binary square-and-multiply."""
        b = self.to_field(base)
        result = jnp.ones_like(b, dtype=jnp.int64)
        e = int(exp)
        if e < 0:
            b = self.inv(b)
            e = -e
        while e > 0:
            if e & 1:
                result = self.mul(result, b)
            b = self.mul(b, b)
            e >>= 1
        return result

    def inv(self, a: ArrayLike) -> jax.Array:
        """Multiplicative inverse a^(p-2) mod p via Fermat's Little Theorem."""
        a_arr = self.to_field(a)
        if jnp.any(a_arr == 0):
            raise ZeroDivisionError("Cannot invert 0 in prime field.")
        return self.pow(a_arr, self.modulus - 2)

    def div(self, a: ArrayLike, b: ArrayLike) -> jax.Array:
        return self.mul(a, self.inv(b))

    def root_of_unity(self, order: int) -> int:
        """Return a primitive N-th root of unity where N = 2^k <= 2^two_adicity."""
        if order <= 0 or (order & (order - 1)) != 0:
            raise ValueError(f"Order must be a positive power of 2, got {order}")
        k = order.bit_length() - 1
        if k > self.two_adicity:
            raise ValueError(
                f"Order 2^{k} exceeds field two-adicity 2^{self.two_adicity} for {self.name}"
            )
        exp = 1 << (self.two_adicity - k)
        return pow(self.two_adic_generator, exp, self.modulus)

    def evaluate_univariate(self, coeffs: jax.Array, x: ArrayLike) -> jax.Array:
        """Evaluate polynomial sum_i coeffs[i] * x^i mod p using Horner's method."""
        coeffs = self.to_field(coeffs)
        x_val = self.to_field(x)
        n = coeffs.shape[0]
        if n == 0:
            return jnp.zeros_like(x_val, dtype=jnp.int64)
        acc = jnp.broadcast_to(coeffs[-1], jnp.shape(x_val))
        for i in range(n - 2, -1, -1):
            acc = self.add(self.mul(acc, x_val), coeffs[i])
        return acc

    def interpolate_small(self, xs: Sequence[int], ys: jax.Array) -> jax.Array:
        """Lagrange interpolation over F_p for small degree polynomials (e.g. Sumcheck rounds)."""
        k = len(xs)
        xs_arr = [int(x) % self.modulus for x in xs]
        ys_arr = [int(y) % self.modulus for y in np.asarray(ys)]
        coeffs = [0] * k
        for i in range(k):
            num = [1]
            denom = 1
            for j in range(k):
                if i == j:
                    continue
                new_num = [0] * (len(num) + 1)
                neg_xj = (self.modulus - xs_arr[j]) % self.modulus
                for deg, c in enumerate(num):
                    new_num[deg] = (new_num[deg] + c * neg_xj) % self.modulus
                    new_num[deg + 1] = (new_num[deg + 1] + c) % self.modulus
                num = new_num
                diff = (xs_arr[i] - xs_arr[j]) % self.modulus
                denom = (denom * diff) % self.modulus
            inv_denom = pow(denom, self.modulus - 2, self.modulus)
            scale = (ys_arr[i] * inv_denom) % self.modulus
            for deg, c in enumerate(num):
                coeffs[deg] = (coeffs[deg] + c * scale) % self.modulus
        return jnp.array(coeffs, dtype=jnp.int64)

    def to_signed(self, x: ArrayLike) -> jax.Array:
        """Convert field elements from [0, p-1] to signed integers in [-(p-1)/2, (p-1)/2]."""
        arr = self.to_field(x)
        half_p = self.modulus // 2
        return jnp.where(arr > half_p, arr - self.modulus, arr)

    def interpolate_and_eval_small(
        self, xs: Sequence[int], ys: Sequence[int], x: int
    ) -> int:
        """Pure-Python Lagrange evaluation at scalar `x mod p` from small nodes `(xs, ys)`."""
        p = self.modulus
        xv = int(x) % p
        xs_m = [int(v) % p for v in xs]
        ys_m = [int(v) % p for v in ys]
        k = len(xs_m)
        acc = 0
        for i in range(k):
            xi = xs_m[i]
            num = 1
            den = 1
            for j in range(k):
                if i == j:
                    continue
                xj = xs_m[j]
                num = (num * ((xv - xj) % p)) % p
                den = (den * ((xi - xj) % p)) % p
            inv_den = pow(den, p - 2, p)
            li = (num * inv_den) % p
            acc = (acc + ys_m[i] * li) % p
        return acc


# BabyBear: p = 15 * 2^27 + 1 = 2013265921
# Primitive root g = 31, two-adicity = 27, two-adic generator = 31^15 mod p = 440564289
BABYBEAR = PrimeField(
    name="BabyBear",
    modulus=2013265921,
    generator=31,
    two_adicity=27,
    two_adic_generator=pow(31, 15, 2013265921),
)

# Mersenne31: p = 2^31 - 1 = 2147483647
# Primitive root g = 7, two-adicity = 1
MERSENNE31 = PrimeField(
    name="Mersenne31",
    modulus=2147483647,
    generator=7,
    two_adicity=1,
    two_adic_generator=2147483646,
)

# Goldilocks: p = 2^64 - 2^32 + 1 = 18446744069414584321
GOLDILOCKS_MODULUS = (1 << 64) - (1 << 32) + 1

DEFAULT_FIELD = BABYBEAR


@dataclass(frozen=True)
class QuadraticExtensionField:
    """Quadratic extension field F_{p^2} = F_p[u] / (u^2 - w) (~62-bit soundness)."""

    base: PrimeField
    non_residue: int = 11  # 11 is a quadratic non-residue in BabyBear

    def add(self, a: jax.Array, b: jax.Array) -> jax.Array:
        """Add two extension elements of shape (..., 2)."""
        return self.base.add(a, b)

    def sub(self, a: jax.Array, b: jax.Array) -> jax.Array:
        return self.base.sub(a, b)

    def neg(self, a: jax.Array) -> jax.Array:
        return self.base.neg(a)

    def mul_by_u(self, a: jax.Array) -> jax.Array:
        """Multiply (a0 + a1 u) by u: u*(a0 + a1 u) = w*a1 + a0*u."""
        a0, a1 = a[..., 0], a[..., 1]
        return jnp.stack([self.base.mul(self.non_residue, a1), a0], axis=-1)

    def mul(self, a: jax.Array, b: jax.Array) -> jax.Array:
        """(a0 + a1 u)(b0 + b1 u) = (a0*b0 + w*a1*b1) + (a0*b1 + a1*b0) u."""
        a0, a1 = a[..., 0], a[..., 1]
        b0, b1 = b[..., 0], b[..., 1]
        c0 = self.base.add(
            self.base.mul(a0, b0),
            self.base.mul(self.non_residue, self.base.mul(a1, b1)),
        )
        c1 = self.base.add(self.base.mul(a0, b1), self.base.mul(a1, b0))
        return jnp.stack([c0, c1], axis=-1)

    def inv(self, a: jax.Array) -> jax.Array:
        """(a0 + a1 u)^(-1) = (a0 - a1 u) / (a0^2 - w * a1^2)."""
        a0, a1 = a[..., 0], a[..., 1]
        norm = self.base.sub(
            self.base.mul(a0, a0),
            self.base.mul(self.non_residue, self.base.mul(a1, a1)),
        )
        inv_norm = self.base.inv(norm)
        return jnp.stack(
            [self.base.mul(a0, inv_norm), self.base.mul(self.base.neg(a1), inv_norm)],
            axis=-1,
        )


@dataclass(frozen=True)
class QuarticExtensionField:
    """Quartic tower extension F_{p^4} = F_{p^2}[v] / (v^2 - u) = F_p[v] / (v^4 - w).

    Provides ~124-bit cryptographic soundness over BabyBear (p^4 ~ 2^123.6).
    Elements have shape `(..., 4)` representing `a0 + a1*u + (b0 + b1*u)*v`,
    where `[..., :2]` is `A in F_{p^2}` and `[..., 2:]` is `B in F_{p^2}`.
    """

    base: PrimeField = BABYBEAR
    non_residue: int = 11

    @property
    def quad(self) -> QuadraticExtensionField:
        return QuadraticExtensionField(self.base, self.non_residue)

    def embed_base(self, x: ArrayLike) -> jax.Array:
        """Embed a base field array `(...)` into `F_{p^4}` `(..., 4)`."""
        x_f = self.base.to_field(x)
        z = jnp.zeros_like(x_f)
        return jnp.stack([x_f, z, z, z], axis=-1)

    def add(self, a: jax.Array, b: jax.Array) -> jax.Array:
        return self.base.add(a, b)

    def sub(self, a: jax.Array, b: jax.Array) -> jax.Array:
        return self.base.sub(a, b)

    def mul(self, a: jax.Array, b: jax.Array) -> jax.Array:
        """(A + B v)(C + D v) = (A*C + u*B*D) + (A*D + B*C) v in F_{p^2}[v]/(v^2 - u)."""
        q = self.quad
        a_lo, a_hi = a[..., :2], a[..., 2:]
        b_lo, b_hi = b[..., :2], b[..., 2:]
        ac = q.mul(a_lo, b_lo)
        bd = q.mul(a_hi, b_hi)
        c_lo = q.add(ac, q.mul_by_u(bd))
        # Karatsuba: A*D + B*C = (A + B)*(C + D) - A*C - B*D
        c_hi = q.sub(q.sub(q.mul(q.add(a_lo, a_hi), q.add(b_lo, b_hi)), ac), bd)
        return jnp.concatenate([c_lo, c_hi], axis=-1)

    def mul_base(self, a: jax.Array, s: jax.Array | ArrayLike) -> jax.Array:
        """Multiply an `F_{p^4}` array `(..., 4)` by a base-field scalar/array `(...)`."""
        s_arr = self.base.to_field(s)[..., None]
        return self.base.mul(a, s_arr)

    def inv(self, a: jax.Array) -> jax.Array:
        """(A + B v)^(-1) = (A - B v) * (A^2 - u * B^2)^(-1)."""
        q = self.quad
        a_lo, a_hi = a[..., :2], a[..., 2:]
        norm = q.sub(q.mul(a_lo, a_lo), q.mul_by_u(q.mul(a_hi, a_hi)))
        inv_norm = q.inv(norm)
        res_lo = q.mul(a_lo, inv_norm)
        res_hi = q.mul(q.neg(a_hi), inv_norm)
        return jnp.concatenate([res_lo, res_hi], axis=-1)

    # ------------------------------------------------------------------
    # Pure-Python scalar F_{p^4} arithmetic (bit-exact with JAX methods)
    # ------------------------------------------------------------------

    @staticmethod
    def scalar_zero() -> FP4:
        return (0, 0, 0, 0)

    @staticmethod
    def scalar_one() -> FP4:
        return (1, 0, 0, 0)

    def scalar_embed(self, x: int) -> FP4:
        return (int(x) % self.base.modulus, 0, 0, 0)

    @staticmethod
    def embed_base_scalar_basis(c: int) -> FP4:
        if c == 0:
            return (1, 0, 0, 0)
        if c == 1:
            return (0, 1, 0, 0)
        if c == 2:
            return (0, 0, 1, 0)
        if c == 3:
            return (0, 0, 0, 1)
        raise ValueError(f"Basis index must be in 0..3, got {c}")

    def scalar_add(self, a: FP4, b: FP4) -> FP4:
        p = self.base.modulus
        return (
            (a[0] + b[0]) % p,
            (a[1] + b[1]) % p,
            (a[2] + b[2]) % p,
            (a[3] + b[3]) % p,
        )

    def scalar_sub(self, a: FP4, b: FP4) -> FP4:
        p = self.base.modulus
        return (
            (a[0] - b[0]) % p,
            (a[1] - b[1]) % p,
            (a[2] - b[2]) % p,
            (a[3] - b[3]) % p,
        )

    def scalar_neg(self, a: FP4) -> FP4:
        p = self.base.modulus
        return (
            (p - a[0]) % p if a[0] % p else 0,
            (p - a[1]) % p if a[1] % p else 0,
            (p - a[2]) % p if a[2] % p else 0,
            (p - a[3]) % p if a[3] % p else 0,
        )

    def scalar_mul_base(self, a: FP4, s: int) -> FP4:
        p = self.base.modulus
        sv = int(s) % p
        return (
            (a[0] * sv) % p,
            (a[1] * sv) % p,
            (a[2] * sv) % p,
            (a[3] * sv) % p,
        )

    def _q_mul(self, a0: int, a1: int, b0: int, b1: int) -> tuple[int, int]:
        p = self.base.modulus
        w = self.non_residue
        c0 = (a0 * b0 + w * ((a1 * b1) % p)) % p
        c1 = (a0 * b1 + a1 * b0) % p
        return c0, c1

    def _q_inv(self, a0: int, a1: int) -> tuple[int, int]:
        p = self.base.modulus
        w = self.non_residue
        norm = (a0 * a0 - w * ((a1 * a1) % p)) % p
        if norm == 0:
            raise ZeroDivisionError("Cannot invert 0 in quadratic extension field.")
        inv_norm = pow(norm, p - 2, p)
        return (a0 * inv_norm) % p, ((-a1) * inv_norm) % p

    def scalar_mul(self, a: FP4, b: FP4) -> FP4:
        p = self.base.modulus
        w = self.non_residue
        a0, a1, a2, a3 = a[0] % p, a[1] % p, a[2] % p, a[3] % p
        b0, b1, b2, b3 = b[0] % p, b[1] % p, b[2] % p, b[3] % p
        ac0, ac1 = self._q_mul(a0, a1, b0, b1)
        bd0, bd1 = self._q_mul(a2, a3, b2, b3)
        # u * (bd0 + bd1 u) = (w * bd1) + bd0 u
        c0 = (ac0 + w * bd1) % p
        c1 = (ac1 + bd0) % p
        s0, s1 = (a0 + a2) % p, (a1 + a3) % p
        t0, t1 = (b0 + b2) % p, (b1 + b3) % p
        m0, m1 = self._q_mul(s0, s1, t0, t1)
        c2 = (m0 - ac0 - bd0) % p
        c3 = (m1 - ac1 - bd1) % p
        return (c0, c1, c2, c3)

    def scalar_inv(self, a: FP4) -> FP4:
        p = self.base.modulus
        w = self.non_residue
        a0, a1, a2, a3 = a[0] % p, a[1] % p, a[2] % p, a[3] % p
        if a0 == 0 and a1 == 0 and a2 == 0 and a3 == 0:
            raise ZeroDivisionError("Cannot invert 0 in quartic extension field.")
        aa0, aa1 = self._q_mul(a0, a1, a0, a1)
        bb0, bb1 = self._q_mul(a2, a3, a2, a3)
        # u * bb = (w * bb1, bb0)
        norm0 = (aa0 - w * bb1) % p
        norm1 = (aa1 - bb0) % p
        inv_n0, inv_n1 = self._q_inv(norm0, norm1)
        res0, res1 = self._q_mul(a0, a1, inv_n0, inv_n1)
        res2, res3 = self._q_mul((-a2) % p, (-a3) % p, inv_n0, inv_n1)
        return (res0, res1, res2, res3)

    def scalar_interpolate_and_eval(
        self, xs: Sequence[int], ys: Sequence[FP4], x: FP4
    ) -> FP4:
        """Pure-Python Lagrange evaluation of small-degree poly `(xs, ys)` at `x in F_{p^4}`."""
        p = self.base.modulus
        xs_m = [int(v) % p for v in xs]
        k = len(xs_m)
        acc = (0, 0, 0, 0)
        x_norm = (x[0] % p, x[1] % p, x[2] % p, x[3] % p)
        for i in range(k):
            xi = xs_m[i]
            num: FP4 = (1, 0, 0, 0)
            den = 1
            for j in range(k):
                if i == j:
                    continue
                xj = xs_m[j]
                diff_x = ((x_norm[0] - xj) % p, x_norm[1], x_norm[2], x_norm[3])
                num = self.scalar_mul(num, diff_x)
                den = (den * ((xi - xj) % p)) % p
            inv_den = pow(den, p - 2, p)
            li = self.scalar_mul_base(num, inv_den)
            term = self.scalar_mul(ys[i], li)
            acc = self.scalar_add(acc, term)
        return acc
