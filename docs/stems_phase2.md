# Stems phase 2: mic and mouth stems from cleared sources (2026-12-03)

Phase 1 (`docs/stems_phase1.md`) gave no reliable gain, and the likely reason was that the leaves where Alosh's labels
most need help (the microphone leaves, kissing, wet mouth) had no cleared stems at all. Phase 2 fills those leaves from
four sources and reruns the stem training against matched controls.

## Sources

Every onboarded creator has signed the training-data petition (Alosh, 2026-12-03), so creators' audio is cleared.
Held-out recordings still never enter.

| source | what | licence | script |
|---|---|---|---|
| Freesound | new text searches per thin leaf, 1–600 s, at most 12 sounds per uploader per leaf | CC0 or CC-BY only; author and licence URL kept on every window | `stem_freesound_p2.py` |
| asmr-yt-chapters | no-talking single-trigger chapters, matched to a leaf by chapter title | creators, consented | `stem_ytc_sources.py` |
| t2a-mommy / t2a-daddy speech gaps | gaps between words in 445 roleplay recordings (1,542 gaps; the transcript's word times give the gaps, 0.5 s trimmed at each end); Gemini names the leaf | creators, consented | `stem_sg_sources.py` |
| creator pool stems | the 1,019 creators' stems from phase 1's inventory (`stems_pool.jsonl`) | creators, consented | `stem_p2_manifest.py` |
| open data | `stems_open_vad.jsonl`, unchanged from phase 1 | FSD50K CC0/BY/NC, AudioSet research | (phase 1) |

Kept out:
- Freesound: minor-coded words in name, tags or description (60 sounds); phone and notification words for vibrator (83);
  every gate_ext48 FSD50K id and every phase-1 Freesound stem (137).
- asmr-yt-chapters and speech gaps: every recording in `held_labels.jsonl` and the two gold kit keys, by recording id,
  and titles with minor-coded words. `stem_p2_manifest.py` checks the held-out recordings and gate_ext48 again on the
  final manifest.
- Pool stems outside the train split (274; these are the people's held-out recordings).

Note: phase 1's runs read `stems_pool.jsonl` with no licence filter, so the 1,019 creators' pool stems (the 745 in the
train split) were already in stem_s0 and stem_s1's mixes. Phase 2 changes their licence tag, re-checks them against the
gold kits and caps them per creator; it does not add them for the first time.

## Pipeline

1. **Cut** (`stem_cut_windows.py`): 5–10 s windows on the active parts of each source, mono 48 kHz mp3. Caps: Freesound 2
   windows per sound, 20 per uploader per leaf, 400 per leaf; asmr-yt-chapters at most 30 per channel per leaf;
   speech gaps 1 window per gap, 6 per creator.
2. **VAD** (`stem_vad_filter.py`): drop windows where Silero VAD hears more than 0.3 s of speech, except mouth and breath
   leaves (VAD fires on moans and breaths) and the speech gaps, whose voice check is Gemini's.
3. **Gemini leaf check** (`stem_gemini_check.py`, gemini-3.1-pro-preview on Vertex, thinking LOW): Gemini is not told the
   intended leaf. It lists every audible sound from Alosh's gold-2 menu and the main one. A window passes when its leaf
   is heard and is the main sound (or another leaf of the same 20-label class, which the stem then takes), with no voice
   or music and nothing else but room tone.
4. **Manifest** (`stem_p2_finalize.py`, then `stem_p2_manifest.py`): checked windows plus the pool stems, held-out and
   gate_ext48 recordings removed, at most 40 stems per creator per leaf and 150 per creator overall. The cap removed 2.
   Two rows whose files were missing on the server were dropped by hand (one pool stem, one speech-gap window whose
   path was over Windows' length limit). Result: `D:/t2a/stems/p2/stems_p2.jsonl`, 2,871 stems, which replaces
   `stems_pool.jsonl` in the phase-2 runs.

A bug found on the way: in a worktree `stem_mixer.leaf_legacy()` found no ontology file and silently mapped every leaf
to "something else". The cut windows carried that wrong legacy label, so the VAD exemption for mouth leaves did not
apply, and the trainer would have taught every new stem as "something else". `leaf_legacy()` now falls back to the
gold-2 menu and fails loudly when neither file is found; the windows were relabelled and VAD was rerun before the
Gemini check and the manifest.

## Stems per leaf, before and after the Gemini check

Windows cut / kept by VAD / passed Gemini, by source. A window that passed can land on a sibling leaf of the same class
(for example a wet-mouth chapter window that Gemini hears as tongue clicking), so "passed" can exceed "VAD".

| leaf | Freesound | asmr-yt-chapters | mommy/daddy gaps (passed) |
|---|---|---|---|
| mic_brushing | 180 / 176 / 7 | 298 / 293 / 128 | 1 |
| mic_touching | 230 / 213 / 4 | 301 / 299 / 6 | 0 |
| mic_scratching | 211 / 198 / 39 | 280 / 267 / 115 | 0 |
| mic_cover | 253 / 233 / 1 | 138 / 130 / 26 | 0 |
| kissing | 177 / 177 / 22 | 7 / 7 / 0 | 1 |
| wet_mouth | 173 / 173 / 14 | 227 / 227 / 26 | 4 |
| lip_smacking | 51 / 51 / 1 | – | 0 |
| tongue_clicking | 38 / 38 / 29 | 0 / 0 / 29 | 4 |
| licking_sucking | 205 / 205 / 34 | 16 / 16 / 25 | 3 |
| finger_flicking_snapping | 128 / 125 / 44 | 107 / 102 / 17 | 0 |
| comb_card_riffling | 147 / 143 / 45 | 28 / 28 / 6 | 0 |
| nail_tapping | 191 / 185 / 41 | 70 / 70 / 56 | 1 |
| moaning | 196 / 196 / 41 | – | 53 |
| vibrator | 237 / 214 / 40 | – | 1 |
| gagging_oral_sex | 140 / 140 / 5 | – | 0 |
| sex_slapping_intercourse | 192 / 130 / 1 | – | 0 |
| chewing / drinking / crunching / tapping (sibling reassignments) | 11 | 3 | 0 |
| **all** | **2,749 / 2,597 / 379** | **1,472 / 1,439 / 437** | **1,005 gaps / 68** |

Why windows failed the check (all sources, 4,141 checked): the intended leaf not heard 2,467; voice or music 1,099;
another sound besides the leaf 374; the main sound in another class 317. For the mic leaves the usual "not heard" case
was Gemini hearing a sibling mic leaf instead (a mic_touching chapter window heard as mic brushing or scratching only):
the rule requires the intended leaf to be heard, so these were dropped rather than moved.

**Final stems per priority leaf in the phase-2 manifest** (after the check, the exclusions and the cap):

| leaf | Freesound | creator pool | asmr-yt-chapters | mommy/daddy gaps | open data (cleared) | total |
|---|---|---|---|---|---|---|
| mic_brushing | 7 | 0 | 128 | 1 | 0 | 136 |
| mic_touching | 4 | 6 | 6 | 0 | 0 | 16 |
| mic_scratching | 39 | 0 | 115 | 0 | 0 | 154 |
| mic_cover | 1 | 0 | 26 | 0 | 0 | 27 |
| kissing | 22 | 16 | 0 | 1 | 0 | 39 |
| wet_mouth | 14 | 0 | 26 | 4 | 0 | 44 |
| lip_smacking | 1 | 0 | 0 | 0 | 0 | 1 |
| tongue_clicking | 29 | 17 | 29 | 4 | 0 | 79 |
| finger_flicking_snapping | 44 | 0 | 17 | 0 | 0 | 61 |
| comb_card_riffling | 45 | 0 | 6 | 0 | 0 | 51 |
| nail_tapping | 41 | 1 | 56 | 1 | 0 | 99 |
| licking_sucking | 34 | 0 | 25 | 3 | 0 | 62 |
| moaning | 41 | 24 | 0 | 53 | 0 (130 AudioSet, research only) | 118 |
| vibrator | 40 | 0 | 0 | 1 | 0 | 41 |

The spot-check page (20 random accepted stems per leaf, not a gate) is `data/stems_p2_spot/index.html` in the main
checkout (gitignored, with its clips beside it).

## Training runs

- **Recipe:** as phase 1's stem_s0 / stem_s1 (v7 init, `--voice-mix 0.5`, mix 0.2/0.4/0.4, human weight 3, rows file
  `rows_v86.jsonl`, 4,000 steps, batch 48), with `--stems stems_open_vad.jsonl stems_p2.jsonl --stem-share 0.25`:
  14,509 stems over 51 leaves under 1,041 voice beds.
- **Controls:** each seed against its matched control on the same rows file with no stems (ctrl_rf_s0, ctrl_rf_s1), and
  also against phase 1's stem_s0/s1 and mix_s0/s1.
- **Runner:** `D:/t2a/exp_fp/fp_stem2_run.py` on the server (waits for 10 idle GPU minutes before every step, deletes
  each run's checkpoint after scoring; predictions stay in `mix_preds/`).
- **Scoring:** as phase 1 step 5. Alosh's 229 gold-2 labels (206 clips, 144 recordings after skips and repeats), macro
  AP over labels with at least 5 of his positives, vocal and physical; paired bootstrap over recordings, 1,000 draws.

| model | vocal | physical | physical, test clips only |
|---|---|---|---|
| stem2_s0 | 0.700 | **0.501** | 0.521 |
| stem2_s1 | 0.698 | 0.450 | 0.464 |
| ctrl_rf_s0 | 0.711 | 0.429 | 0.503 |
| ctrl_rf_s1 | 0.699 | 0.461 | 0.541 |
| stem_s0 (phase 1) | 0.708 | 0.462 | 0.498 |
| stem_s1 (phase 1) | 0.710 | 0.417 | 0.466 |
| mix_s0 | 0.701 | 0.425 | 0.503 |
| mix_s1 | 0.690 | 0.456 | 0.576 |
| stem2x4_s0 (share 0.4, seed 0) | 0.702 | 0.461 | 0.473 |

| difference (95% CI) | vocal | physical |
|---|---|---|
| stem2_s0 minus ctrl_rf_s0 | −0.011 [−0.038, +0.021] | +0.073 [−0.024, +0.116] |
| stem2_s1 minus ctrl_rf_s1 | −0.002 [−0.030, +0.037] | −0.012 [−0.066, +0.058] |
| **both seeds minus both controls** | **−0.006** [−0.023, +0.019] | **+0.030** [−0.031, +0.078] |
| both seeds minus phase 1 stem_s0/s1 | −0.010 [−0.026, +0.009] | +0.036 [−0.037, +0.070] |
| both seeds minus mix_s0/s1 | +0.003 [−0.019, +0.026] | +0.035 [−0.036, +0.075] |
| stem2x4_s0 minus ctrl_rf_s0 | −0.009 [−0.038, +0.020] | +0.032 [−0.050, +0.090] |
| stem2x4_s0 minus stem2_s0 (share 0.4 vs 0.25) | +0.002 [−0.028, +0.029] | −0.040 [−0.079, +0.033] |

**Share 0.4** (seed 0 only) is no better than 0.25. Microphone touching is +0.056 over the control (0.25 gave +0.039 on
this seed), and crinkling is −0.121, so the crinkling drop grows with the stem share.

**Per label** (AP, mean of both seeds minus mean of both controls; seed 0 / seed 1 in brackets; Alosh's positives in
parentheses):

- Up:
  - spraying +0.139 (+0.244 / +0.034; 5 positives)
  - cutting +0.117 (+0.254 / −0.021; 6)
  - **microphone touching +0.085 (+0.039 / +0.130; 37)**: the only label that is up on both seeds and has many positives.
    It is +0.037 over phase 1's stem runs.
  - breathing +0.041 (−0.011 / +0.093; 8)
  - sticky +0.028 (+0.108 / −0.052; 7)
- Flat: kissing −0.001 (49), oral sounds −0.005 (31), liquid 0.000, scratching +0.010.
- Down:
  - crinkling −0.107 (−0.059 / −0.154; 9 positives): down on both seeds, and −0.138 against phase 1's stem runs.
  - moaning −0.041 (−0.052 / −0.030; 42)
  - tapping −0.029 (−0.038 / −0.019; 14)
  - normal speech −0.018 and whispering −0.015 (mixed signs across seeds).

**Reading.**
- **Mic stems help the mic label.** Microphone touching is the label phase 2 was built for, and it rose on both seeds
  (+0.085 on 37 positives). That is the first per-label gain that holds on both seeds.
- **Overall, still not significant.** Physical AP is +0.030 over the matched controls with both seeds pooled, and every
  interval straddles zero. Seed 0 is strongly positive (+0.073), seed 1 slightly negative (−0.012), the same split between
  seeds as phase 1. Vocal AP is unchanged.
- **Kissing and oral sounds did not move.** They already sit high (0.88, 0.64), and the new kissing and wet-mouth stems
  are few (39 and 44).
- **Moaning and crinkling went down on both seeds.** Moaning's new stems are mostly speech gaps and Freesound clips;
  some of the gap moans may carry breathy voice that Gemini let through, which would blur moaning against speech. The
  crinkling drop is on 9 positives. A possible cause is the per-creator cap, which trimmed the creators' crinkling pool
  stems (the largest single leaf in phase 1), but it isn't tested.

## Still thin or not helped

Target: 100 checked stems per leaf, as in phase 1. "Needed" is the gap to 100, or a reason when the leaf has enough
stems but did not improve.

| leaf | stems now | status | needed |
|---|---|---|---|
| mic_touching | 16 | thin: Gemini rejected 96% of the windows (usually it heard brushing, scratching or nail tapping instead) | 85 more; Alosh's own recordings (recording list, tier 1) |
| mic_cover | 27 | thin | 75 more |
| lip_smacking | 1 | thin: Freesound "lip smack" mostly fails (chewing, kissing) | 100 more |
| kissing | 39 | thin, and the label did not move | 60 more, close-mic and with no voice; Alosh's recordings |
| wet_mouth | 44 | thin, and oral sounds did not move | 55 more |
| sex_slapping_intercourse | 1 | thin: 130 Freesound windows passed VAD, but Gemini heard the leaf in almost none | 100 more; consenting performers |
| gagging_oral_sex | 5 | thin | 95 more; consenting performers |
| vibrator | 41 | thin | 60 more |
| comb_card_riffling | 51 | thin | 50 more |
| finger_flicking_snapping | 61 | thin | 40 more |
| licking_sucking | 62 | thin | 40 more |
| tongue_clicking | 79 | near target | 20 more |
| nail_tapping | 99 | at target | none |
| mic_brushing | 136 | enough; counted in microphone touching, which rose | none |
| mic_scratching | 154 | enough; same | none |
| moaning | 118 | enough stems, but the label went down | listen to the speech-gap moans on the spot-check page; drop any with voice before adding more |
| crinkling | (phase 1 pool) | not helped: down on both seeds | check whether the creator cap or the new mic stems cause it, with a run without the cap |

**Next:**
- Seed 2 for stem2 and ctrl_rf, to settle the seed 0 / seed 1 split.
- Relax the Gemini rule for the mic leaves: let a mic_touching window move to the sibling mic leaf Gemini heard (today
  it is dropped). 255 mic windows already cut failed only this way or with extra sounds (main sound a mic leaf, no voice), so this could add up to about 250 mic stems.
- Alosh's own recordings for mic_touching, mic_cover, kissing, wet mouth and lip smacking.

## Files

- Scripts (this branch): `stem_freesound_p2.py`, `stem_ytc_sources.py`, `stem_sg_sources.py`, `stem_cut_windows.py`,
  `stem_vad_filter.py`, `stem_gemini_check.py`, `stem_p2_finalize.py`, `stem_p2_manifest.py`; the `leaf_legacy()` fix
  in `stem_mixer.py`.
- Server: `D:/t2a/stems/p2/stems_p2.jsonl` and `win/` (the windows), `D:/t2a/exp_fp/fp_stem2_run.py`,
  `stem2_run.log`, `mix_preds/stem2_*.npz`.
- Spot-check page: `data/stems_p2_spot/index.html` (main checkout, gitignored).
