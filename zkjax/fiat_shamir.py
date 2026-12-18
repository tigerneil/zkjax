"""Fiat-Shamir cryptographic transcript for non-interactive ZK proofs."""

from __future__ import annotations

import hashlib
import struct
from typing import Sequence
import jax
import numpy as np

from zkjax.field import DEFAULT_FIELD, FP4, PrimeField


class FiatShamirTranscript:
    """Domain-separated Fiat-Shamir sponge transcript using Blake2b-256 + field reduction.

    Ensures deterministic, collision-resistant non-interactive challenge generation
    across Prover and Verifier.
    """

    def __init__(
        self,
        domain_label: str = "zkjax-transparent-ai-v1",
        field: PrimeField = DEFAULT_FIELD,
    ) -> None:
        self.field = field
        self._state = hashlib.blake2b(
            domain_label.encode("utf-8"), digest_size=32
        ).digest()
        self._counter = 0

    def clone(self) -> "FiatShamirTranscript":
        copy = FiatShamirTranscript(field=self.field)
        copy._state = self._state
        copy._counter = self._counter
        return copy

    def absorb_bytes(self, label: str, data: bytes) -> None:
        h = hashlib.blake2b(digest_size=32)
        h.update(self._state)
        h.update(b"|absorb_bytes|")
        h.update(label.encode("utf-8"))
        h.update(len(data).to_bytes(8, "little"))
        h.update(data)
        self._state = h.digest()

    def absorb_ints(self, label: str, values: Sequence[int] | jax.Array | np.ndarray) -> None:
        arr = np.asarray(values, dtype=np.int64).reshape(-1) % self.field.modulus
        self.absorb_bytes(label, arr.tobytes())

    def squeeze_challenge(self, label: str = "challenge") -> int:
        """Squeeze a uniform random challenge in F_p."""
        h = hashlib.blake2b(digest_size=32)
        h.update(self._state)
        h.update(b"|squeeze|")
        h.update(label.encode("utf-8"))
        h.update(self._counter.to_bytes(8, "little"))
        digest = h.digest()
        self._state = digest
        self._counter += 1
        val = int.from_bytes(digest[:16], "little")
        return val % self.field.modulus

    def squeeze_challenges(self, count: int, label: str = "challenges") -> list[int]:
        return [self.squeeze_challenge(f"{label}_{i}") for i in range(count)]

    def absorb_fp4(
        self, label: str, values: Sequence[FP4] | jax.Array | np.ndarray
    ) -> None:
        """Absorb one or more quartic extension elements `(..., 4)` into the transcript."""
        arr = np.asarray(values, dtype=np.int64).reshape(-1) % self.field.modulus
        self.absorb_bytes(label, arr.tobytes())

    def squeeze_challenge_fp4(self, label: str = "challenge_fp4") -> FP4:
        """Squeeze a uniform random challenge in `F_{p^4}` (~124-bit soundness)."""
        return (
            self.squeeze_challenge(f"{label}_c0"),
            self.squeeze_challenge(f"{label}_c1"),
            self.squeeze_challenge(f"{label}_c2"),
            self.squeeze_challenge(f"{label}_c3"),
        )

    def squeeze_challenges_fp4(
        self, count: int, label: str = "challenges_fp4"
    ) -> list[FP4]:
        return [self.squeeze_challenge_fp4(f"{label}_{i}") for i in range(count)]

    def squeeze_query_indices(
        self, num_queries: int, domain_size: int, label: str = "queries"
    ) -> list[int]:
        """Squeeze `num_queries` indices in `[0, domain_size - 1]`."""
        if domain_size <= 0:
            raise ValueError(f"domain_size must be positive, got {domain_size}")
        indices: list[int] = []
        for i in range(num_queries):
            h = hashlib.blake2b(digest_size=32)
            h.update(self._state)
            h.update(b"|query|")
            h.update(f"{label}_{i}".encode("utf-8"))
            h.update(self._counter.to_bytes(8, "little"))
            digest = h.digest()
            self._state = digest
            self._counter += 1
            idx = int.from_bytes(digest[:8], "little") % domain_size
            indices.append(idx)
        return indices

    def grind_pow(self, pow_bits: int, label: str = "pow") -> int:
        """Grind a Fiat-Shamir proof-of-work nonce with `pow_bits` leading zero bits.

        No-op (returns 0 without mutating transcript state) when `pow_bits <= 0`,
        preserving bit-exact transcripts for zero-PoW development profiles.
        """
        if pow_bits <= 0:
            return 0
        if pow_bits > 28:
            raise ValueError(f"pow_bits must be <= 28 for CPU interactive grinding, got {pow_bits}")

        challenge_seed = hashlib.blake2b(
            self._state + b"|pow_seed|" + label.encode("utf-8"), digest_size=32
        ).digest()
        shift = 64 - pow_bits
        nonce = 0
        while True:
            h = hashlib.blake2b(
                challenge_seed + struct.pack("<Q", nonce), digest_size=32
            ).digest()
            if (int.from_bytes(h[:8], "big") >> shift) == 0:
                break
            nonce += 1

        self.absorb_bytes(f"pow_nonce:{label}", struct.pack("<Q", nonce))
        return nonce

    def verify_pow(self, nonce: int, pow_bits: int, label: str = "pow") -> bool:
        """Verify a Fiat-Shamir proof-of-work nonce and absorb it into the transcript."""
        if pow_bits <= 0:
            return nonce == 0
        if pow_bits > 28 or nonce < 0 or nonce >= (1 << 64):
            return False

        challenge_seed = hashlib.blake2b(
            self._state + b"|pow_seed|" + label.encode("utf-8"), digest_size=32
        ).digest()
        h = hashlib.blake2b(
            challenge_seed + struct.pack("<Q", nonce), digest_size=32
        ).digest()
        shift = 64 - pow_bits
        if (int.from_bytes(h[:8], "big") >> shift) != 0:
            return False

        self.absorb_bytes(f"pow_nonce:{label}", struct.pack("<Q", nonce))
        return True
