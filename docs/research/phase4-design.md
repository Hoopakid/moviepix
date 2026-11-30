# Phase 4 design — 64 px (draft for review)

Status: **draft 2026-11-30, not agreed.** Nothing here has been trained. The measurements below are CPU-only
(and one short CPU export), taken on 2026-11-30.

## Goal

Give sprites that are too big for the 32 px canvas a model that works at their own size, instead of shrinking them
2x into 32 px as the demo does today. A 36-40 px character shrunk to 18-20 px loses its eyes, buttons and outline
(see `docs/research/figures/phase4/lexlom-full-vs-half.png`). Small sprites stay on E1b, which is already good at them.

## What exists (verified 2026-11-30)

| Fact | Number | Where |
|---|---|---|
| LPC characters at 64 px (validation, 400 refs) | height p5/50/95 = 47/49/58 px; feet on row 61 (85%), 62 (9%), 63 (6%); centre x 28-34.5; 1070 opaque pixels median (1276 p95) | `lpc64v3` |
| LPC at 32 px | height 24/25/29; feet row 30 (85%) / 31 | `lpc32v3` |
| First 64 px model `copy_animator_64` | 36k steps x 4 = 144k examples, ~7.5 h, 5.8 ex/s, 5.3 GB GPU; one-shot exact 0.758 (0.771 colour) | decision 0016, wave 3 |
| Warm-started `copy_animator_64_sc` (alpha head + self-conditioning) | +16k steps x 4 = 64k examples, ~4.5 h, 4.8 ex/s; **0.806 exact (colour)**; no style augmentation | decision 0018, wave 3 |
| Why augmentation matters | Without it (c32v2_new) out-of-style silhouettes broke and models over-moved: IoU Ninja 0.698 -> 0.880, Antifarea 0.633 -> 0.809 with E1b's recipe; Puny "moved" 0.48 vs truth 0.11 | `docs/research/e1b-eval.log` |
| 64 px on small sprites | Knight/Ranger (16x24) at 1x in 64: silhouettes collapse (IoU 0.26-0.62 vs 0.86-0.89 for the still sprite) | wave 3 |
| Seed noise (E1b seed 2) | up to ~0.04 on a pack's walk motion F1; LPC exact within 0.002 | `phase2-design.md` 2026-11-28 |
| Big sprites we already have (E3 training packs, 1/2 in packs32) | Lexlom 25 (36-40 px tall, public domain), Foozle 6 (CC0), Bumblebee 8-dir 2 colours of 1 design (45 px, CC0) = 32 designs | `data/built/packs32` |
| Big sprites in the final test | Robocelot 11 (about 34 px, CC-BY) | `data/built/final32` |

### Speed at 64 px (native onnxruntime, CPU, this Mac, measured 2026-11-30)

Exported `copy_animator_64_sc` with the Phase 3 exporter (colour limit 96):

| Model | Threads | 8 frames | 13 frames |
|---|---|---|---|
| 32 px E1b (shipping, fp32) | 4 | 32 ms | 46 ms |
| 64 px, Phase 3 export | 4 | 237 ms | 439 ms |
| 64 px, Phase 3 export | 2 | 318 ms | 552 ms |
| **64 px, opaque keys only (prototype)** | 4 | **108 ms** | not measured |

Profile of the Phase 3 export at 64: ~80% of the time is the copy step over all 4096 canvas pixels (mask 22%,
the two matmuls 39%, softmax and concat 13%); convolutions are 16%. The prototype passes only the reference's
opaque pixels as copy keys (indices computed by the page). Its frames were **identical** to the full export on 64
validation examples, and it is 2.3x faster. In the browser, WASM was 2-4x slower than native at 32 px, so 64 px is
estimated at **~250-400 ms for 8 frames** in the browser: over the 200 ms target, which is set for a native 4-core CPU
(`README.md`), not for the browser.

### A pack-reading bug found on 2026-11-30

The Lexlom sheet (1516 px wide) is not one 32 px grid: after the 9th character of each row the sprites start at x=880,
half a cell off. `scripts/build_packs32.py` reads one grid, so **lexlom-9 to lexlom-14 are cut across two cells**
(found by checking which sprites touch their cell edge). E3 trained on these 6 of its 63 characters; its verdict
stands (the seed-2 result shows its Puny drop is real), but the note belongs with the E3 record. Step 1 fixes the reader
(second grid from x=880) before `dev64` is built, and the `dev64` count is redone after the fix.

### Two Phase 3 values that are 32-only

- `actions.json` writes the pivot as `[S//2, S-2]`. That is right at 32 (16, 30) but wrong at 64: LPC feet sit on
  row 61, so the pivot is (32, 61), as `scripts/oos_walk.py` already uses.
- The colour limit K=64 fits 32 px (max 50 colours). At 64, LPC characters have up to 65 colours (decision 0008),
  so 64 px needs K=96.

## Decisions to agree

### D1. Which sprites go to the 64 px model — recommend: route by size

| Option | For | Against |
|---|---|---|
| **A. Route by size (recommended)** | Sprite fits the 32 canvas at 1x -> E1b (32). Otherwise fits 64 at 1x -> 64 px model. Otherwise shrink 2x into 64. Small sprites never meet the 64 model, so the known collapse cannot happen. | Two models to download (~5 MB each int8); a sprite near the 30-32 px border could go either way |
| B. One 64 px model for everything | One model | Must learn 16 px sprites at 64; wave 3 shows it collapses; would need E1-strength augmentation (shrink to 0.5), and E1's stronger setting cost 3.4 points on LPC |
| C. Keep 32 only, upscale output | Nothing to train | Detail is lost before the model sees the sprite; that is the problem Phase 4 is for |

With A, the 64 model sees sprites from ~30 to 64 px tall, i.e. 0.6-1.3 of an LPC body (49 px). E1b's gentle size
augmentation (x0.625, x0.75) already covers the small end, so **no new augmentation is needed**.

### D2. Recipe — recommend: E1b's recipe at 64, warm-started from `copy_animator_64_sc`

- Same model shape as every 64 px run so far (`channels [32,64,128,128]`, dim 64), alpha head, self-conditioning 0.4.
- E1b's data recipe: `lpc64v3` (byte-identical characters to `lpc64v2`, plus part maps), `augment = 0.25`,
  `augment_gentle = true`, `subsample = 0.25`.
- **Warm start from `copy_animator_64_sc`** (0.806 on LPC, no augmentation). From scratch, one night gives only
  ~140k examples, about a quarter of what E1b saw at 32 px; the warm start keeps the 208k examples already spent.
  Same splits (`lpc64v3` = `lpc64v2` characters), so no validation character leaks into training.
- Alternative tried on paper and **not** recommended: starting from E1b (32 px) weights. Every weight fits except
  the position table (32x32 -> 64x64), but the convolutions learned 25 px bodies, not 49 px ones.
- Settings for a usable Mac (as every run): `nice`, `caffeinate`, 2 CPU threads, MPS cap 0.6, one GPU job.

### D3. Run length — recommend: one night, 32k steps (~7.5 h + ~45 min scoring)

4 examples/step (2 characters x 2), 4.8-5.8 examples/s measured -> 32k steps = 128k examples in ~7.5 h.
Step 2 measures the real speed for 200 steps first and sets the step count to fit 8 h.

### D4. Pass marks — freeze before training (proposal)

Scored on new sets built in step 1 and on LPC; baselines measured in step 2, **before** the run.

1. **LPC 64:** validation exact (256 examples, one-shot, colour) >= `copy_animator_64_sc` - 0.01
   (re-measured in step 2 with today's scorer; wave 3 gave 0.806).
2. **Big sprites, detail** (`dev64`: Lexlom, Foozle, Bumblebee 8-dir at 1x in 64; drawn directions only, averaged
   per design): walk exact higher than **E1b on the same sprite shrunk to 32 and scaled back up 2x** (what users get
   today), with the paired 95% interval above 0.
3. **Big sprites, motion:** walk motion F1 not more than 0.03 below that E1b path (mean over designs).
4. **Big sprites, appearance:** walk exact >= the still sprite; IoU >= still - 0.02.
5. **Seeds:** if mark 1 or 3 is within 0.05 of failing, train a second seed before deciding (Phase 2 rule).
6. **Speed:** opaque-keys export, native CPU, 4 threads: 8 frames <= 200 ms. Browser time is measured and reported;
   the page shows progress while it runs.
7. **Final test:** scored once, in Phase 5, for the released pair (E1b for small sprites, the 64 model for Robocelot).

### D5. The `dev64` test set — recommend: the E3 training packs, at their own size

Phase 4 trains on LPC only, so the big E3 training packs (Lexlom, Foozle, Bumblebee 8-dir; 32 designs) are free to
use as the big-sprite dev set. Built by the packs32 code at 64 with the 64 px pivot (32, 61). The E1b comparison path
uses the same sprite shrunk 2x with the lpc64 -> lpc32 downscaler, so the two line up pixel for pixel when scaled
back. If a later phase trains on these packs, a new dev set is needed.

### D6. Browser — recommend: both models, 64 loaded only when needed

- Export change: copy keys are the opaque pixels only (new inputs `key_idx`, `key_colour`; prototype already exact).
  Also used for 32 px, which gets faster too.
- `actions.json` gets the measured pivot per size; K=96 at 64.
- The page picks the model by size (D1), loads the 64 px file the first time it is needed, and says which model ran.
- WebGPU stays off until the Phase 3 mismatch is understood.

## Steps

| # | Step | Machine | Time |
|---|---|---|---|
| 1 | Fix the Lexlom sheet reader; size-aware pivot and colour limit; opaque-keys export (with parity tests at 32 and 64); `dev64` build + its 32 px twin; scorer for the E1b-shrunk path | CPU only | ~2 h of my work, ~5 min of compute |
| 2 | Short GPU checks: baselines on `dev64` (E1b-shrunk, `copy_animator_64_sc`, still sprite), LPC 64 re-score, 200-step speed and memory probe of the run config. **Then freeze the marks with the owner.** | short GPU | ~20-30 min |
| 3 | The Phase 4 run (seed 1) and automatic scoring | **overnight GPU, owner's go** | ~7.5 h + 45 min |
| 4 | Only if mark 1 or 3 is close: seed 2 | overnight GPU, owner's go | ~8 h |
| 5 | Export (fp16/int8), routing in the page, browser timing; owner checks it | CPU + browser | ~2 h |

If `copy_animator_64_sc` already passes marks 1-4 in step 2, step 3 is still worth one night (it has no style
augmentation, and E1b's recipe is what fixed out-of-style silhouettes at 32 px), but the owner may choose to skip it.

## Open questions for the owner

1. Route by size (D1-A)? Or one 64 model for all sprites?
2. Warm start from `copy_animator_64_sc` (D2)?
3. Use the E3 training packs as the 64 px dev set (D5)?
4. Browser time at 64 px of ~250-400 ms for 8 frames, with a progress note: acceptable for the demo?
5. Budget: one night guaranteed, a second only if the seed rule asks for it. OK?
