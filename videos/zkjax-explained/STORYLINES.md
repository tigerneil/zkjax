# Storylines — `zkjax` v0.2 Explainer Video

**Recommended: Storyline A ("Follow the `[4 × 4]` Tensor")** — because following one concrete private `[4 × 4]` prompt tensor from the API trust gap into a `1.05 s` verified `ZKReceipt` makes GKR, LogUp, and Unified BaseFold physically clear to a first-time viewer.

---

## Storyline A (Picked): Follow the `[4 × 4]` Tensor
- **Device & Form:** Worked example + object-to-object chain across three machined blueprint stages. Every mathematical step happens to the same `[4 × 4]` input tensor (`tokens`) passing through `private_transformer(p, tokens)` (`153` private parameters, `54` gates); each scene opens out of an object on screen in the last scene.
- **First 2 seconds:** Frame 0 opens on a cool anodized-aluminum bench (`#DCE2E8`): on the left, a private `[4 × 4]` prompt matrix (`tokens`); on the right, a locked `153-param` Transformer vault (`model_root: 0x5f9a…`); across the wire between them, a vermilion inspection stamp lands: *"Did THESE weights compute THIS output?"*
- **Beats:** `Hook (API trust gap on [4×4] prompt & 153-param vault) → Tension & Reveal (flat R1CS O(MKN) gate blowup struck through vs @zkjax.verifiable 54-gate trace) → Proof 1 (Pallas BabyBear kernels + Thaler O(log K) Sumcheck & 42.9% virtual wires cut: 70 → 40) → Proof 2 (4096-entry LogUp + Euclidean rescale R ∈ [-64, 63] + Unified Monomial BaseFold single lde_root) → Payoff & Claim (511.2 KB proof verified in 1.05 s — 4.6× faster than 4.80 s prove, +0.5 tamper rejected → "Prove the model ran. Keep weights and prompts private.")`
- **Look:** Machined aluminum plate (`#DCE2E8`), deep Prussian hardware blueprint (`#0F2942`), and crisp verification sheet (`#F4F6F8`); carbon-steel ink `#101820` / chalk `#F2F6FA`, blueprint cobalt `#1D4ED8`, signal vermilion `#E03E1A` rationed to one focal proof element per shot; `Outfit` 800 display + `Inter` 600 diagram labels + `IBM Plex Mono` 600 code & tabular metrics; square `4px`-chamfered plates with `6px` hard offset shadows.
- **Sound:** Crisp Foley SFX on visible actions (`typing` on `@zkjax.verifiable`, `click` on decorator/verifier lock, `whoosh` on the two world transitions, `pop` on `42.9%` wire cut and `lde_root` seal, `10s riser` cresting into `bass impact` when `1.05 s VERIFIED` lands); silent of music offline (ready for a 116 BPM minimal pulse bed via HeyGen or `--audio`).

---

## Storyline B: The `+0.5` Forgery Audit
- **Device & Form:** Courtroom forensics + split screen collapsing to one. Two identical-looking Transformer API responses—one honest, one subtly shifted by `+0.5` or swapped onto a cheaper model—run side-by-side through `zkjax` v0.2's cryptographic checks until the forged pane shatters at `verify()`.
- **First 2 seconds:** Frame 0 splits vertically down `x = 960` on stark slate `#E5E7EB`: left label `HONEST MODEL (153 params)`, right label `CHEAP SWAP (+0.5 drift)`, both claiming the exact same API response badge.
- **Beats:** `Hook (two identical API claims) → Tension (v0.1 modular rescale R' = X - S·Y' lets forgery slip unless range-checked) → Reveal (@zkjax.verifiable v0.2 audit pipeline) → Proof (Euclidean LogUp [-64, 63] catches R' overflow; Unified BaseFold catches split-tree mismatch; salted Poseidon2 hides private prompt) → Payoff (right pane stamps REJECTED at 1.05 s; left pane expands full-frame VERIFIED) → Claim ("Don't trust the API header. Verify the receipt.")`
- **Look:** Two-tone forensic dossier (`#E5E7EB` vs `#18181B`), `Oswald` 700 condensed headers, `Source Code Pro` hex traces, hazard amber `#D97706` and crimson `#DC2626` audit stamps.
- **Sound:** Mechanical relay clicks per gate check, tense low-frequency riser across the split audit, sharp stamp thud on `REJECTED`, clean resolve hit on `VERIFIED`.

---

## Storyline C (Bold Alternative): 215 Rounds Inside BabyBear
- **Device & Form:** A number lands + endless zoom out from silicon register to full Transformer receipt. Opens at extreme macro inside a single 31-bit BabyBear register ($p = 2013265921$) and pulls continuously outward through Pallas kernels, Sumcheck rounds, and BaseFold Merkle layers.
- **First 2 seconds:** Frame 0 fills 80% of the screen width with giant `Archivo Black` numerals `2,013,265,921` (`15 · 2^27 + 1`) snapping two 31-bit operands inside a 64-bit `int64` lane without overflow.
- **Beats:** `Hook (31-bit BabyBear + F_{p^4} 123.6-bit tower in one register) → Pullback 1 (Pallas (N/2,) butterfly running NTT & Fast Möbius Transform in one cached XLA executable) → Pullback 2 (215 Sumcheck rounds folding 54 Transformer gates while dropping 30 transient wires) → Pullback 3 (Salted Poseidon2 Merkle tree sealing 511.2 KB receipt) → Payoff & Claim (camera reaches 1:1 benchmark clock hitting 1.05 s verify vs 4.80 s prove)`
- **Look:** Stark broadside poster planes (`#111315` carbon black and `#F45B24` cadmium orange hard-edged blocks, zero gradients), `Archivo Black` giant numerals at `120–180px`, `Space Mono` `30px` register annotations.
- **Sound:** Percussive beat-cut ticks synced to powers-of-two halving (`2^12 → 2^6 → 2^0`), culminating in a single sub-bass drop at `1.05 s`.
