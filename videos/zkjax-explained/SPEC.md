# `SPEC.md` — `zkjax` v0.3 Explainer Film ("Follow the `[4 × 4]` Tensor")

```text
GOAL:    The viewer understands how zkjax v0.3 turns a standard JAX Transformer into a 76.9 KB F_{p^4} zero-knowledge proof verified in 85.2 ms—without exposing weights or prompts, and without R1CS matrix blowup.
OUTPUT:  HyperFrames, 1920 x 1080, 30 fps
TIME:    45.0 s x 30 fps = 1350 frames (5 scenes across 3 physical stages; Foley SFX clock, no music bed offline)
LOOK:    Medium: Machined Anodized Blueprint & Verification Dossier (zero gradients, zero blur-glass, hard offset plates).
         World 1 (Home / Problem, 0.0-7.5s): Anodized Aluminum Plate #DCE2E8 with 24px structural ruler ticks (#BDC7D2 at 1px), ink #101820.
         World 2 (Compiler & Pallas Hardware Blueprint, 7.5-34.5s): Deep Prussian Blueprint #0F2942 with 48px blueprint grid (#1B3B5A at 1px), chalk ink #F2F6FA, secondary cyan-chalk #7DD3FC, muted steel #94A3B8.
         World 3 (Verification Sheet, 34.5-45.0s): Crisp Signal Paper #F4F6F8 with 2px carbon borders #101820, slate secondary #334155, cobalt #1D4ED8.
         Rationed Accent: Signal Vermilion #E03E1A — strictly 1 focal role per shot (the unverified '?' gap, '@zkjax.verifiable', '42.9% CUT' wire drop, '3 PACKED ROOTS' seal, '85.2 ms' verify bar + 'TAMPER REJECTED' stamp, and final '85.2 ms' highlight).
         Typography (all bundled):
           - Display: 'Outfit', weight 800, 58-76 px, line-height 1.08, tracking -0.03em.
           - Body / Diagram Labels: 'Inter', weight 600-700, 28-34 px (strictly >= 28 px everywhere), line-height 1.25, tracking -0.01em.
           - Code / Math / Tabular Numbers: 'IBM Plex Mono', weight 600, 28-36 px (strictly >= 28 px), font-variant-numeric: tabular-nums.
         Surfaces & Depth: 4px corner radius (machined plates, never 999px pills), 2px solid structural stroke, hard contact shadow 6px 6px 0px rgba(16, 24, 32, 0.18) on light worlds and 6px 6px 0px rgba(5, 13, 22, 0.45) on Prussian blueprint.
OBJECTS: 1. The Worked Carrier — `tokens [4 x 4]`: A physical 4x4 numeric matrix tile (Q7 quantized integers / float32 values) with a carbon/chalk header tab that travels across every scene from input prompt to verified receipt.
         2. The Model Vault — `tf_params (153 params)`: Heavy bolted steel-bordered module showing `wq, wk, wv, wo, rms1, rms2, w1, w2` locked behind `model_root: 0x5f9a...c81e`.
         3. `@zkjax.verifiable` Code Plate: Crisp dark-slate editor block (`#091929` with `2px solid #7DD3FC`) holding the real 4-line Python decorator and `private_transformer(p, tokens)` signature.
         4. Pallas Kernel Tile & GKR Wire Bus: 16-lane BabyBear register block (`p = 2013265921`) connected to a physical 70-wire bus where 30 transient wires detach and drop away, leaving 40 solid committed wires.
         5. LogUp + 1-Pass Batched BaseFold Press: 4,096-row (`2^12`) lookup rule + Euclidean remainder gauge `[-64, +63]` feeding a Fast Möbius + F_{p^4} barycentric fold that batches 190 openings -> 3 packed Poseidon2 roots (`76.9 KB`).
         6. `ZKReceipt` Benchmark & Tamper Scale: Horizontal bar race (`419.1 ms` v0.2 Unbatched vs `85.2 ms` v0.3 Batched F_{p^4} = `4.9x` faster, `3.8x` smaller, `+92.9b` soundness, `135x` vs prove; `MLP 25.1 ms`, `Llama-2H 111.2 ms`) + `+0.5` tamper test rejected on contact.
MOTION:  Enter: `expo.out` / `power4.out` (12-18 frames = 0.40-0.60 s).
         Move / Morph / Camera: `power3.inOut` / `power2.inOut` (14-20 frames = 0.47-0.67 s).
         Exit / Zoom-through: `power3.in` (8-12 frames = 0.27-0.40 s, 40-50% shorter than entrance).
         Stamp / Lock: damped mechanical settle `back.out(1.35)` on scale/position only (10 frames = 0.33 s), never on opacity or color.
         Title entrances varied per scene (no universal fade+slide-up):
           - S1: Per-word blur-in (`blur(6px) -> 0`, opacity `0 -> 1`, 4 frames each, 2-frame stagger, zero translate).
           - S2: Decorator types in character-by-character; headline reveals by horizontal `clip-path: inset(0 100% 0 0) -> inset(0 0% 0 0)` in 12 frames.
           - S3: Per-word ink-darken/brighten (`#47627D -> #F2F6FA`, 3-frame stagger, zero translate).
           - S4: Whole-line optical focus (`blur(8px) -> 0` in 5 frames, zero translate).
           - S5: Tabular count-up (`1.35 s` duration) + crisp per-word blur-in on the final one-line claim, held dead still for `3.8 s`.
SHOTS:   - Shot 1 (`s1-trust`, frames 0-225, 0.0-7.5s): Frame 0 shows `tokens [4x4]` private prompt wired to locked `153-param` Transformer vault on `#DCE2E8` aluminum. Title lands (`0.2-3.4s`): "How do you prove THIS model ran—privately?" At `2.2s`, vermilion `? UNVERIFIED API` clamp drops onto the wire; at `4.2s`, a cheap swapped weight plate (`+0.5 DRIFT`) tries to impersonate the output; at `6.8s` (`click` + `whoosh`), camera zooms into the center Python bridge plate, expanding `#091929/#0F2942` to fill the frame.
         - Shot 2 (`s2-trace`, frames 225-465, 7.5-15.5s): Inside World 2 (`#0F2942`). `@zkjax.verifiable(frac_bits=7, privacy="full_zk")` types onto `private_transformer(p, tokens)` (`typing` SFX at `7.7s`). At `9.6s`, top-right shows flat R1CS exploding `(M x K x N)` constraints—immediately struck through in vermilion; below it (`11.2s`), `jax.make_jaxpr` traces our `[4x4]` tensor cleanly into `54` layered gates (`RMSNorm -> Q·K^T -> Softmax -> FFN`). At `14.8s`, the `Q · K^T` gate carries across to center-left.
         - Shot 3 (`s3-pallas-gkr`, frames 465-750, 15.5-25.0s): On `#0F2942`, `Q · K^T` expands into a `jax.experimental.pallas` BabyBear (`p = 2013265921`, `F_{p^4}` active 123.6-bit tower) tiled kernel (`16.0s`). At `18.4s`, Thaler MatMul Sumcheck folds `[4x4] x [4x4]` in `O(log K)` rounds (`245` rounds across the block). At `21.2s` (`pop` SFX), GKR `select_committed_wires` physically detaches 30 transient wires (`70 -> 40` wires, `42.9%` cut!), plus zero-Sumcheck `slice_cols` & `concat_cols`. At `24.3s`, the 40-wire bus morphs into the lookup & commitment press.
         - Shot 4 (`s4-logup-basefold`, frames 750-1035, 25.0-34.5s): On `#0F2942`, left half (`25.4s`) runs `exp` / `rsqrt` through `4,096`-row (`2^12`) LogUp + Euclidean rescale `X_raw = 128·Y + R` clamping `R in [-64, 63]`. Right half (`29.0s`, `pop` SFX at `31.0s`, `10s riser` begins quietly at `26.75s`): 1-pass Interleaved Batched BaseFold batches `222` claims across `190 -> 3` column-packed roots (`76.9 KB`) with `2Q` Vandermonde blinding + 124-bit Poseidon2 salts. At `33.8s` (`whoosh`), the seal floods outward into crisp `#F4F6F8`.
         - Shot 5 (`s5-payoff`, frames 1035-1350, 34.5-45.0s): World 3 (`#F4F6F8` Verification Sheet). At `34.8s–38.5s`, horizontal benchmark chart draws in (`419.1 ms` v0.2 vs vermilion `85.2 ms` v0.3 — `4.9x` faster verify, `3.8x` smaller, `+92.9b` soundness, `135x` vs `11.5s` prove; `25.1 ms` MLP, `111.2 ms` Llama-2H), cresting with `bass impact` at `36.8s`. At `38.2s` (`click`), `+0.5` tampered receipt hits `verify()` and stamps `REJECTED`. At `40.4s`, board clears smoothly into final poster claim: "Prove the model ran. Keep weights and prompts private." + exact v0.3 specs, held dead still `41.2s–45.0s` (`3.8s` hold).
BANNED:  - Black or dark navy void with floating small elements;
         - Glow, bloom, neon, lens flares, glowing orbs, decorative particles;
         - Purple/blue gradients, mesh gradients, glassmorphism cards;
         - Cream/off-white paper + serif display + italic accent words + "01 / 02" labels + small mono caps eyebrows + 999px pill chips;
         - Everything centered; universal fade-and-slide-up entrances;
         - Drifting/scaling text while being read; breathing/pulsing UI loops;
         - Corner HUD brackets, decorative frame borders, docked corner logo;
         - Three cards in a row, KPI dashboard grids, bullet slides, text < 28px.
QA:      - f=0 (0.0s): Non-empty thumbnail! `tokens [4x4]` + `153-param` vault + headline visible and crisp.
         - f=120 (4.0s): `? UNVERIFIED` + `+0.5 DRIFT` swap threat clearly legible, zero overlap.
         - f=330 (11.0s): `@zkjax.verifiable` code plate + R1CS struck through + `54`-gate `make_jaxpr` pipeline clear.
         - f=660 (22.0s): BabyBear Pallas tile + `215` Sumcheck rounds + `70 -> 40` (`42.9%` cut) wire bus visible.
         - f=945 (31.5s): LogUp `[-64, 63]` Euclidean gauge + Unified BaseFold single `lde_root` sealed.
         - f=1160 (38.7s): `4.80 s` vs `1.05 s` (`4.6x` faster) bar chart + `+0.5 TAMPER REJECTED` stamp legible at 360px phone width.
         - f=1290 (43.0s): Final claim poster dead still, >= 28px everywhere, WCAG AA contrast passing across all samples.
```
