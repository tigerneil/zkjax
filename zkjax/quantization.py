"""Fixed-point quantization and non-linear activation lookup tables over F_p."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import erf
import jax
import jax.numpy as jnp
import numpy as np

from zkjax.field import DEFAULT_FIELD, PrimeField


@lru_cache(maxsize=None)
def _cached_activation_arrays(
    frac_bits: int,
    table_bits: int,
    modulus: int,
    kind: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Build and cache canonical F_p lookup arrays `(table_in, table_out)` as NumPy int64."""
    scale = 1 << frac_bits
    min_int = -(1 << (table_bits - 1))
    max_int = (1 << (table_bits - 1)) - 1

    q_in = np.arange(min_int, max_int + 1, dtype=np.int64)
    x_float = q_in.astype(np.float64) / scale
    eps = 1.0 / scale

    if kind == "relu":
        y_float = np.maximum(0.0, x_float)
    elif kind == "gelu":
        erf_vec = np.vectorize(erf)
        y_float = 0.5 * x_float * (1.0 + erf_vec(x_float / np.sqrt(2.0)))
    elif kind == "silu":
        y_float = x_float / (1.0 + np.exp(-np.clip(x_float, -20.0, 20.0)))
    elif kind == "sigmoid":
        y_float = 1.0 / (1.0 + np.exp(-np.clip(x_float, -20.0, 20.0)))
    elif kind == "tanh":
        y_float = np.tanh(x_float)
    elif kind == "exp":
        max_float = float(max_int) / scale
        y_float = np.exp(np.clip(x_float, -20.0, np.log(max(max_float, 1.0)) + 1.0))
    elif kind == "reciprocal":
        safe_x = np.where(
            np.abs(x_float) < eps,
            np.where(x_float < 0.0, -eps, eps),
            x_float,
        )
        y_float = 1.0 / safe_x
    elif kind == "rsqrt":
        safe_pos = np.maximum(x_float, eps)
        y_float = 1.0 / np.sqrt(safe_pos)
    elif kind == "identity":
        y_float = x_float
    else:
        raise ValueError(f"Unsupported activation lookup kind: {kind}")

    q_out = np.clip(
        np.rint(y_float * scale).astype(np.int64),
        min_int,
        max_int,
    )
    t_in = np.mod(q_in, modulus).astype(np.int64)
    t_out = np.mod(q_out, modulus).astype(np.int64)
    return t_in, t_out


@lru_cache(maxsize=None)
def _cached_range_array(low: int, high: int, modulus: int) -> np.ndarray:
    """Build and cache canonical F_p range table `[low, high] mod p`."""
    if high < low:
        raise ValueError(f"Invalid range [{low}, {high}]")
    vals = np.arange(low, high + 1, dtype=np.int64)
    return np.mod(vals, modulus).astype(np.int64)


@dataclass(frozen=True)
class QuantConfig:
    """Configuration for fixed-point quantization into a prime field F_p.

    Attributes:
        frac_bits: Fractional precision bits `s` (scale factor `S = 2^s`).
        table_bits: Bit-width for non-linear lookup tables (size `2^table_bits`).
        field: Underlying prime field `F_p`.
    """

    frac_bits: int = 6
    table_bits: int = 11
    field: PrimeField = DEFAULT_FIELD

    @property
    def scale(self) -> int:
        return 1 << self.frac_bits

    @property
    def max_int(self) -> int:
        return (1 << (self.table_bits - 1)) - 1

    @property
    def min_int(self) -> int:
        return -(1 << (self.table_bits - 1))

    @property
    def remainder_bounds(self) -> tuple[int, int]:
        """Exact signed remainder interval `[rem_low, rem_high]` for Euclidean rescaling."""
        half_s = self.scale // 2
        return -half_s, self.scale - 1 - half_s

    def quantize_signed(self, x: jax.Array | np.ndarray | float) -> jax.Array:
        """Quantize float array to signed integers in `[min_int, max_int]`."""
        arr = jnp.asarray(x, dtype=jnp.float64)
        scaled = jnp.rint(arr * self.scale).astype(jnp.int64)
        return jnp.clip(scaled, self.min_int, self.max_int)

    def quantize(self, x: jax.Array | np.ndarray | float) -> jax.Array:
        """Quantize float array into canonical field elements `[0, p - 1]`."""
        q_signed = self.quantize_signed(x)
        return self.field.to_field(q_signed)

    def dequantize(self, field_elem: jax.Array, scale_power: int = 1) -> jax.Array:
        """Dequantize canonical field elements back to float64."""
        signed = self.field.to_signed(field_elem)
        denom = float(self.scale**scale_power)
        return signed.astype(jnp.float64) / denom

    def rescale_field(self, raw_field_elem: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Rescale a double-scaled field element `y_raw` (scale S^2) back to scale S.

        Uses exact Euclidean floor-half-up division over Z:
            `y_rescaled = floor((signed_raw + floor(S / 2)) / S)`
            `remainder  = signed_raw - S * y_rescaled`
        satisfying:
            1. `y_raw == S * y_rescaled + remainder (mod p)`
            2. `remainder in [-floor(S / 2), S - 1 - floor(S / 2)]`
            3. `y_rescaled in [min_int, max_int]`
        which makes `(y_rescaled, remainder)` provably unique in F_p without wrap-around.

        Returns:
            `(y_rescaled_field, remainder_field)`
        """
        signed_raw = self.field.to_signed(raw_field_elem)
        half_s = self.scale // 2
        q_exact = jnp.floor_divide(signed_raw + half_s, self.scale)
        if bool(jnp.any((q_exact < self.min_int) | (q_exact > self.max_int))):
            max_seen = int(jnp.max(jnp.abs(q_exact)))
            raise ValueError(
                f"Rescaled fixed-point value {max_seen} exceeds QuantConfig table_bits={self.table_bits} "
                f"range [{self.min_int}, {self.max_int}]; increase `table_bits`."
            )
        rem_signed = signed_raw - q_exact * self.scale
        return self.field.to_field(q_exact), self.field.to_field(rem_signed)

    def build_activation_table(self, kind: str) -> tuple[jax.Array, jax.Array]:
        """Build quantized `(table_inputs, table_outputs)` in F_p for an activation/non-linear op.

        Supported kinds: `'relu'`, `'gelu'`, `'silu'`, `'sigmoid'`, `'tanh'`,
        `'exp'`, `'reciprocal'`, `'rsqrt'`, `'identity'`.
        """
        t_in, t_out = _cached_activation_arrays(
            self.frac_bits, self.table_bits, self.field.modulus, kind
        )
        return jnp.asarray(t_in, dtype=jnp.int64), jnp.asarray(t_out, dtype=jnp.int64)

    def build_range_table(self, low: int, high: int) -> jax.Array:
        """Build canonical field elements `[low, high] mod p` for range lookup proofs."""
        arr = _cached_range_array(low, high, self.field.modulus)
        return jnp.asarray(arr, dtype=jnp.int64)

    def apply_activation_in_field(self, x_field: jax.Array, kind: str) -> jax.Array:
        """Evaluate the quantized lookup activation on field elements `x_field`."""
        signed = self.field.to_signed(x_field)
        clamped = jnp.clip(signed, self.min_int, self.max_int)
        idx = clamped - self.min_int
        _, table_out = self.build_activation_table(kind)
        return table_out[idx]
