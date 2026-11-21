# Review Log — `zkjax-explained` (v0.3.0)

**Target:** `videos/zkjax-explained/` (`1920×1080`, `30 fps`, `45.0 s`)  
**Storyboard:** `STORYLINES.md` Storyline A ("Follow the `[4 × 4]` Tensor") updated to verified `zkjax` v0.3.0 metrics.

---

## 1. Automated Gate Summary (`hyperframes check`)

Report ID: `ffcaed65-691f-44ab-9da7-3acdd6133f07` (`ok: true`):

- **Runtime:** `0` errors, `0` warnings.
- **Layout:** `0` errors, `0` warnings, `0` info across `9` timeline samples (`2.5s..42.5s`) and transition windows.
- **Motion:** `0` errors, `0` warnings across `300` sampled timestamps (`index.motion.json`).
- **Contrast:** `127 / 127` elements passed WCAG checks across `5` scene midpoints.
- **Craft:** `0` errors, `0` warnings across `360` sampled steps (`0.125 s` resolution).
- **Audio:** `0` errors, `0` warnings.
- **Lint:** `0` errors; `4` non-blocking `timeline_track_too_dense` style hints (`s1-trust.html`, `s2-trace.html`, `s3-pallas-gkr.html`, `s4-logup-basefold.html`) reflecting intentional multi-layer panel tracks within each scene composition.

---

## 2. Visual Contact-Sheet Inspection (`snapshot --review`)

Inspected `review-beats.jpg`, `review-seam-01.jpg`–`review-seam-04.jpg`, and `review-phone.jpg`:

- **P0 Issues Found and Resolved During Review:**
  1. **Variable Text Duplication (`s1-trust.html`, `s5-payoff.html`):** HyperFrames `data-var-text="hookHeadline"` and `data-var-text="finalClaim"` appended plain text inside elements containing colored `<span>` words, causing duplicate headlines (`"Did THOSE weights compute THIS prediction?Did THOSE..."` and repeated `"private."`). Fixed by removing `data-var-text` attributes and cleaning unused variable entries in `index.html`.
  2. **R1CS Stamp & Strike Occlusion (`s2-trace.html`):** `#s2-r1cs-stamp` initially overlapped `"Tables"` in `.s2-r1cs-hdr` (`coveredFraction: 0.22`), and the horizontal strike line partially occluded `.s2-r1cs-desc` (`0.17`). Fixed by integrating `#s2-r1cs-stamp` (`28 px`) into the `.s2-r1cs-hdr` flex row and placing `#s2-r1cs-strike` cleanly below the description lines.
  3. **Reading Floor Warnings (`s2-trace.html`):** Full-viewport `inset: 0` `.s2-layer` wrappers on later timed clips interrupted visibility probing on `#s2-headline` and `#s2-dec-line` (`line_unread`). Fixed by sizing panel `.clip` boxes to their element bounds, switching reveals to optical blur/opacity, and adding `immediateRender: false` to exit tweens.
  4. **Transition Overlap (`s3-pallas-gkr.html`):** Adjusted `#s3-left-wrap` / `#s3-sumcheck-plate` exit fade (`8.62s`, `immediateRender: false`) before `#s3-gkr-plate` morphs left at `8.88s`, eliminating the transition overlap finding.
  5. **Metric Alignment & Line Wrapping (`s1`–`s5`, `assets/zkjax-data.js`, `SPEC.md`):** Updated all displayed figures to verified v0.3.0 `examples/benchmark_suite.py` outputs (`190 -> 3` PCS openings, `76.85 KB` / `80.75 KB` wire binary, `85.17 ms` Transformer verify [`4.92x` faster vs v0.2 unbatched `419.09 ms`, `135.0x` vs prove], `107.04-bit` active $\mathbb{F}_{p^4}$ soundness, `25.13 ms` MLP, `111.23 ms` Llama-2H Decoder Block) and eliminated orphan word wraps.

- **Verified State (`ee222e59-e33a-4eda-aac8-46b2bdc2a212`):**
  - All `11` beat frames in `review-beats.jpg` and `review-phone.jpg` render crisply with legible typography at desktop and `360 px` phone width, zero duplicated text, zero clipped edges, and clean transitions at `7.5 s`, `15.5 s`, `25.0 s`, and `34.5 s`.

---

## 3. Delivered Render & Audio Telemetry

Rendered artifact: `renders/zkjax-explained.mp4` (`--quality delivery`):

- **`ffprobe` Inspection:**
  - Container duration: `45.000000 s`
  - File size: `5,299,221` bytes (`~5.1 MB`)
  - Video stream: `h264`, `1920×1080`, `30/1` fps
  - Audio stream: `aac`, `48,000 Hz`, stereo (`2` channels)
- **`hyperframes audio` Inspection** *(Note: audio was measured algorithmically via `hyperframes audio --json`, not heard directly)*:
  - Integrated loudness: `-18.1 LUFS` (short-term max `-17.6 LUFS`)
  - Sample peak: `-8.4 dBFS`, True peak: `-8.3 dBTP`
  - Clipping count: `0`
  - Detected spectral-flux onsets align cleanly with visual SFX hits (`1.295 s`, `4.825 s`, `7.015 s`, `8.20–8.78 s`, `10.695 s`, `21.395 s`, `27.495 s`, `30.81 s`, `33.965 s`, peak hit at `36.823 s`, `38.225 s`). No music bed is bundled offline; a music bed can be added in the HyperFrames desktop app or on Track 4 via `data-volume` ducking.
