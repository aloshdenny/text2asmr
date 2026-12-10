# Stems phase 3: creator-consented YouTube stems and Gemini re-assignment (2026-12-05)

Phase 2 (`docs/stems_phase2.md`) left a dozen leaves short of 100 checked stems, mic touching worst of all (16): Gemini
rejected 96% of its windows, usually because it heard a sibling mic leaf instead. Phase 3 adds two things:

1. **New sources**: creator-consented YouTube videos (Alosh asked each creator; list in `data/stems_yt_consented.txt`)
   and about 40 videos from the Rithmic ASMR channel, picked for the thin leaves by title, mic sounds first.
2. **Re-assignment**: a window whose intended leaf Gemini does not hear passes as the leaf it does hear, when that leaf
   is one of the targeted leaves. The same rule was applied again to phase 2's stored Gemini answers, so phase 2's
   rejected windows came back without new calls.

## Sources

| source | videos | licence |
|---|---|---|
| consent list (`data/stems_yt_consented.txt`) | 15: kissing ×3, finger flicking, gagging ×2, massage gun, wet mouth, comb, lotion, sex slapping, 4 chaptered mixed-trigger videos | creators, consented |
| Rithmic ASMR channel | 41 of 472 (22 h of 272 h): titles with mic touching / tapping, windscreen / mic cover / mic cupping, tongue clicking, mouth sounds, hand sounds, comb, cards | creator, consented |

All four chaptered videos and the comb video are Rithmic videos too, so the channel gives 45 videos in all.

- **Downloads**: yt-dlp 2026.08.19 (`yt-dlp -U` failed with GitHub's 403 rate limit, so the old version ran), audio
  only, `--sleep-requests 2 --sleep-interval 5 --max-sleep-interval 15`, one download at a time, no cookies. At 03:38
  every request hit "Sign in to confirm you're not a bot". After a 20-minute pause all 55 videos downloaded, lotion
  included. The research server was offline (see below), so the fallback through its IP was not needed. Raw audio was
  deleted after cutting (the info.json files are kept with the scratch files).
- **Skipped or empty**: `8pnLMlBJ3bE` (Clicky ASMR Sounds) has only clicking chapters, and clicking isn't a thin leaf, so
  it gave no sources. Ten more Rithmic videos gave no stems:
  - `5xfbHB7R6Ew`, `eMC-OTtvZF8`, `ZBnESO2zO7c`: no window in their mapped spans passed the cut's activity test.
  - `6AHReKoh7ko` (55 cut, all failed, whispers), `UIzlRsiJwhw` (30 cut, 16 failed VAD), and `06IL14cnJ8M`,
    `1WHxRpdh5Iw`, `EQf45uWFbuU`, `SwHPzPvXKcE`, `oNvlFcB35SI` (1–3 windows each): every window failed VAD or Gemini.
  - `bClFfEfOiUU`: its 3 passing windows were cut by the caps.

  Nothing was minor-coded (titles, chapters and descriptions were checked).
  No video is in the held-out labels, the gold kits or gate_ext48. Three (SW8wKUMT4hQ, XiU0l946ScU,
  mrXHczQ9dcQ) are also in asmr-yt-chapters (windows are de-duplicated by uid only, so a window can overlap a phase-2 one).
- **Leaves**: chapter titles were mapped with phase 2's `leaf_of` rules (one sound per chapter). A video with no chapter
  that maps takes the leaf hint from the consent list, or the Rithmic title pick. `O-aZFy2uBpg` ("gulping sounds") was
  hinted as drinking, and the massage gun as vibrator, so that Gemini decides. Script: `stem_yt_p3_sources.py`.

## Pipeline

Same as phase 2, with three changes:

1. **Cut** (`stem_cut_windows.py`): 5–10 s windows inside chapters, or the whole video minus 20 s at each end. The spans
   were split into 60-s pieces with at most 3 windows each, at most 60 windows per video per leaf, and at most 400 per
   leaf: 1,371 windows.
2. **VAD** (`stem_vad_filter.py`): unchanged (mouth and breath leaves exempt). It dropped 42, all on the mic, comb and
   hand leaves (Rithmic whispers): 1,329 left.
3. **Gemini** (`stem_gemini_check.py`, gemini-3.1-pro-preview, thinking LOW; gemini-4-hydrogen as the fallback on hard
   429s, which never triggered): **new rule, re-assignment.** When the intended leaf is not heard, the window passes as
   Gemini's main sound when:
   - that sound is one of the 17 targeted leaves (mic, mouth, sex and hand leaves: `REASSIGN_TO`);
   - every other sound is in its class or is room tone;
   - and there is no voice or music.

   The rule is restricted to the targeted leaves on purpose. On phase 2's windows an open rule would also have moved
   ~800 windows into nature, crinkling, clicking, bubbling and so on, and crinkling already fell in phase 2. `--rejudge`
   applies the rule to phase 2's stored answers without new calls.
4. **Hand exclusions**:
   - 31 lotion-video windows that Gemini re-assigned to mouth leaves (wet mouth, licking) were dropped: lotion hand
     sounds can't be mouth sounds.
   - Additions to leaves already at target were capped at 100 each (nail tapping, mic brushing, mic scratching): re-assignment
     wanted to add 311 nail tapping and 224 mic scratching stems, which would have shifted the mix away from the thin
     leaves (435 rows cut this way).
5. **Manifest** (`stem_p3_manifest.py`):
   - The phase-2 manifest (2,871) is unchanged, and new rows are added to it.
   - The held-out checks are the same as in phase 2, by recording and video id.
   - De-duplicated by uid.
   - Capped at 40 per creator per leaf and 150 per creator, counted on top of the creator's phase-2 stems. Rithmic ASMR
     is capped at 120 per leaf and 600 overall.
   - The script fails if any new row's legacy label differs from `stem_mixer.leaf_legacy()[leaf]`.
   - Result: **3,640 stems** (`D:/t2a/stems/p3/stems_p3.jsonl`).
6. **Legacy mapping check (step 4)**: every new row maps to its class. "Something else" gets only the leaves that belong
   there (vibrator 60, comb 40, finger flicking 33, gagging 3), as in the gold-2 menu.

## Windows per source, before and after Gemini

Cut / after VAD / passed Gemini / in the manifest, per video, with the leaves the kept stems landed on.

| video | creator | cut / VAD / pass / kept | kept as |
|---|---|---|---|
| 4HcwZvxy_dw massage gun (1 h) | Soa ASMR | 60 / 60 / 42 / 40 | vibrator 40 |
| a91un36DbUw Extreme Wet Kisses | ASMR Marc | 58 / 58 / 44 / 40 | licking_sucking 40 (all re-assigned from kissing) |
| NFblrnCm_bM Boyfriend Gently Kisses | Shadow Combine | 60 / 60 / 18 / 18 | tongue_clicking 12, wet_mouth 3, licking 3 |
| FQsJ5RfBQ-M Kissing You To Sleep | ASMR Pretty Princess | 29 / 29 / 3 / 3 | kissing 2, wet_mouth 1 |
| gCeviI2aR04 Wet Mouth Sounds (1 h) | shayley asmr | 60 / 60 / 26 / 26 | wet_mouth 10, licking 10, tongue_clicking 4, chewing 1, mic_scratching 1 |
| mrXHczQ9dcQ Pure Fast Hand Sounds | lofiluvasmr | 52 / 52 / 17 / 15 | finger_flicking 14, tongue_clicking 1 |
| lgUGHBmGXAc Lotion Hand Sounds | Starry Eyed ASMR | 60 / 60 / 33 / 2 | lotion 1, nail_tapping 1 (31 mouth re-assignments dropped by hand) |
| xpBNFhgwcFo "sus clapping" (17 s) | Sound Effect all FX | 2 / 2 / 0 / 0 | – (Gemini did not hear sex slapping) |
| tgNLxPv367Y SPEED ASMR (43 s) | The new asmr | 3 / 3 / 0 / 0 | – |
| O-aZFy2uBpg gulping sounds (26 s) | lemon KITTY CHANNEL AFNAN FAN | 1 / 1 / 0 / 0 | – |
| XPVkE5l4894 First Time Trying Mouth Sounds | Rithmic ASMR | 53 / 53 / 39 / 39 | wet_mouth 27, tongue_clicking 7, licking 3, chewing/crunching 2 |
| 6n3YPAov1NU Tk Skt (Layered) | Rithmic ASMR | 60 / 60 / 24 / 21 | tongue_clicking 21 |
| RcvCfdxaS0Y Pure Comb Sounds | Rithmic ASMR | 60 / 60 / 44 / 29 | comb 11, nail_tapping 10, mic_scratching 4, tongue_clicking 3, mic_touching 1 |
| 34 mic-titled or chaptered Rithmic videos | Rithmic ASMR | 584 / 544 / 282 / 125 | mic_scratching 42, mic_brushing 33, nail_tapping 23, mic_cover 10, tongue_clicking 9, mic_touching 7, comb 1 |
| 4 hand-sound Rithmic videos | Rithmic ASMR | 97 / 96 / 42 / 23 | mic_scratching 10, nail_tapping 5, tapping 3, mic_touching 3, finger_flicking 2 |
| 6AHReKoh7ko Baseball Card | Rithmic ASMR | 55 / 54 / 0 / 0 | – (whispers) |
| y0JDTnbsHV4 Mic Cupping Whispers | Rithmic ASMR | 60 / 60 / 11 / 10 | tongue_clicking 5, licking 3, mic_scratching 1, wet_mouth 1 |
| **all 55** | | **1,371 / 1,329 / 626 / 392** | |

Why new windows failed (703 of 1,329): voice or music 310, intended leaf not heard and nothing to re-assign to 284,
other sounds alongside 81, main sound in another class 28. Of the 626 that passed, 374 were re-assigned. The largest
moves were:
- mic_touching → mic_scratching 73, nail_tapping 66, mic_brushing 18
- kissing → licking_sucking 47, tongue_clicking 12
- comb → nail_tapping 22
- finger_flicking → nail_tapping 14, mic_scratching 13

Phase 2's stored answers under the new rule: 619 of 3,536 failures re-assigned (Freesound 242, asmr-yt-chapters 377).
The largest moves were:
- mic_touching → nail_tapping 74, mic_brushing 47, mic_scratching 44
- mic_scratching ↔ mic_brushing 61
- wet_mouth → tongue_clicking 41

The new rule saved few mic_touching windows (5 of phase 2's, 4 of phase 3's). Gemini rarely names "microphone touching"
at all, and mostly hears touching as scratching, brushing or nail tapping.

## Stems added per leaf (manifest)

| leaf | phase 2 | added | of which phase-2 windows re-assigned | phase-3 re-assigned | phase-3 as intended | phase 3 total |
|---|---|---|---|---|---|---|
| mic_touching | 16 | 16 | 5 | 4 | 7 | **32** |
| mic_cover | 27 | 37 | 27 | 3 | 7 | **64** |
| mic_brushing | 135 | 100 (capped) | 67 | 15 | 18 | 235 |
| mic_scratching | 154 | 100 (capped) | 42 | 40 | 18 | 254 |
| kissing | 39 | 3 | 1 | 0 | 2 | **42** |
| wet_mouth | 44 | 53 | 11 | 5 | 37 | 97 |
| lip_smacking | 1 | 0 | – | – | – | **1** |
| tongue_clicking | 79 | 136 | 73 | 34 | 29 | 215 |
| licking_sucking | 62 | 64 | 5 | 46 | 13 | 126 |
| finger_flicking_snapping | 61 | 33 | 17 | 1 | 15 | 94 |
| comb_card_riffling | 51 | 40 | 28 | 1 | 11 | 91 |
| nail_tapping | 99 | 100 (capped) | 61 | 37 | 2 | 199 |
| vibrator | 41 | 60 | 20 | 0 | 40 | 101 |
| gagging_oral_sex | 5 | 3 | 3 | 0 | 0 | **8** |
| sex_slapping_intercourse | 1 | 0 | – | – | – | **1** |
| moaning | 118 | 17 | 17 | 0 | 0 | 135 |
| lotion, chewing, crunching, tapping | – | 7 | 0 | 0 | 7 | – |
| **all** | **2,871** | **769** | **377** | **186** | **206** | **3,640** |

## Results (2026-12-09)

Same recipe as phase 2 (share 0.25, rows file, v7 init, 4,000 steps, batch 48), scored on Alosh's gold-2 answers
(206 clips, 144 recordings), macro AP, paired bootstrap over recordings (1,000 draws).

| run | vocal | physical |
|---|---|---|
| ctrl_rf_s0 / s1 (no stems) | 0.711 / 0.699 | 0.429 / 0.461 |
| stem2_s0 / s1 (phase 2) | 0.700 / 0.698 | 0.501 / 0.450 |
| stem3_s0 / s1 (phase 3) | 0.702 / 0.697 | 0.459 / 0.446 |

| comparison (both seeds) | physical | vocal |
|---|---|---|
| phase 3 minus controls | +0.007 [-0.024, +0.061] | -0.006 [-0.026, +0.015] |
| phase 3 minus phase 2 | -0.023 [-0.051, +0.035] | +0.001 [-0.021, +0.016] |

Per label, mean of both seeds, controls -> phase 2 -> phase 3: microphone touching 0.567 -> 0.652 -> 0.617;
crinkling 0.536 -> 0.430 -> 0.535 (phase 2's drop is gone); scratching 0.228 -> 0.238 -> 0.293; moaning 0.829 -> 0.788 -> 0.795.

**Verdict**: not adopted. 769 more checked stems gave no measurable gain over phase 2 or over no stems.

No crowd-majority score: 20 gold clips have 3 or more site answers (30 needed).

## Credits

Creator-consented audio (Alosh asked each creator before sending the links):
- Rithmic ASMR (youtube.com/@RithmicASMR): 45 videos, mic, mouth, hand, comb and tongue-clicking stems.
- Soa ASMR: massage gun video (4HcwZvxy_dw).
- shayley asmr: wet mouth sounds (gCeviI2aR04).
- ASMR Marc: extreme wet kisses (a91un36DbUw).
- Shadow Combine: gentle kisses (NFblrnCm_bM).
- ASMR Pretty Princess: kissing (FQsJ5RfBQ-M).
- lofiluvasmr: fast hand sounds (mrXHczQ9dcQ).
- Starry Eyed ASMR: lotion hand sounds (lgUGHBmGXAc).
- Sound Effect all FX, The new asmr, lemon KITTY CHANNEL AFNAN FAN: downloaded, but no stem passed.

Phase-2 credits (Freesound authors, asmr-yt-chapters channels, roleplay creators) carry over through the phase-2 manifest
and the re-assigned phase-2 windows, whose rows keep author and licence.

## Files

- Scripts (this branch):
  - `stem_yt_p3_sources.py` (new);
  - `stem_gemini_check.py` (re-assignment rule, `--rejudge`, `FALLBACK`);
  - `stem_p2_finalize.py` (marks re-assigned rows);
  - `stem_p3_manifest.py` (new).
- Server:
  - `D:/t2a/stems/p3/stems_p3.jsonl`, and `D:/t2a/stems/p3/win/` (new windows);
  - re-assigned phase-2 windows added to `D:/t2a/stems/p2/win/`;
  - `D:/t2a/exp_fp/fp_stem3_run.py`, `stem3_run.log`, `mix_preds/stem3_*.npz`.
- Spot-check page: `data/stems_p3_spot/index.html` in the main checkout (gitignored). It has up to 20 added stems per
  leaf, each marked as re-assigned or as intended.

## Gap-window retrain (2026-12-09)

zcode's 42,714 two-labeller windows (479 YouTube recordings + 79 Tumblr rows; none shares a recording with the held-out clips) added as 25% of each batch to the ctrl_rf recipe (`--gap-share 0.25`, rows by `scripts/stem_gap_rows.py`), seeds 0 and 1, scored on Alosh's gold-2 labels.

| | vocal | physical |
|---|---|---|
| ctrl_rf s0 / s1 | 0.711 / 0.699 | 0.429 / 0.461 |
| gap s0 / s1 | 0.686 / 0.685 | 0.504 / 0.471 |

Paired over recordings, gap minus control: physical +0.042 [-0.025, +0.072], vocal -0.019 [-0.042, +0.014]. The two seeds disagree (+0.075 vs +0.009). Not adopted.

## MixBench + ChapterBench (2026-12-09)

Two test sets that need no human labels and no GCP. Six models (ctrl / stem3m / gapm, seeds 0 and 1), same recipe as the gap retrain, checkpoints kept on the research server (`D:/t2a/ckpts/<name>/best`).

- **MixBench** (synthetic, certain labels): unseen stems + carved-out recordings mixed under held-out voices, 2,000 multi-sound and 2,000 single-sound clips. Macro AP over 11 physical labels.
- **ChapterBench** (real audio): 1,114 ten-second windows from 265 creator-titled chapters in 30 public videos (test only, never training). Label = the sound named in the chapter title; negatives are windows from chapters titled with another of our sounds (noisy). Macro AP over 9 labels with at least 5 chapters; bootstrap over videos.

| model (mean of 2 seeds) | MixBench multi | MixBench single | ChapterBench |
|---|---|---|---|
| ctrl | 0.249 | 0.168 | 0.371 |
| stem3m (stems 25 %) | 0.309 | 0.205 | 0.399 |
| gapm (gap rows 25 %) | 0.241 | 0.165 | 0.368 |

Paired difference vs ctrl (95 % CI): stem3m MixBench multi +0.059 [0.040, 0.076], single +0.037 [0.013, 0.065]; ChapterBench +0.028 [0.002, 0.053]. gapm: null on all three. Seed-to-seed control noise is about 0.01-0.017.

Reading: the stem gain is real on synthetic mixes and carries over to real audio at roughly half the size, with a CI that barely clears zero. The gap windows add nothing on either set. Gold-2 (Alosh's labels) earlier showed no gain from stems, so the stem effect is small outside synthetic conditions.

## Idea 2: real windows as stems (2026-12-09)

`scripts/stem_real_stems.py` turns real 10 s windows (rows_v86_gap: exactly one physical label positive, every voice/mouth label an unmasked negative, then a voice screen with ctrl_mb_s0, p<=0.25) into stems: 4,610 windows from 976 recordings (cap 12 per recording, 600 per label; held-out and MixBench-excluded recordings removed). Two recipes, two seeds each, stem share 0.25: `realm` = sound-library stems + real windows, `realonly` = real windows only.

| model (mean of 2 seeds) | MixBench multi | MixBench single | ChapterBench |
|---|---|---|---|
| ctrl | 0.249 | 0.168 | 0.371 |
| stem3m (library stems) | 0.309 | 0.205 | 0.399 |
| realm (library + real) | 0.316 | 0.214 | 0.396 |
| realonly (real only) | 0.279 | 0.185 | 0.415 |

Paired vs ctrl: realm MixBench +0.066 [0.048, 0.080] / +0.046 [0.019, 0.084], ChapterBench +0.025 [-0.001, 0.052]; realonly MixBench +0.029 [0.012, 0.049] / +0.017 [-0.003, 0.048], ChapterBench +0.043 [0.021, 0.062]. realonly vs stem3m: MixBench -0.030 / -0.020 (worse), ChapterBench +0.016 [-0.014, 0.037] (not separable).

Reading: real-only stems are the best on real chapters (the only arm whose interval is clearly above zero and above control by more than seed noise) but worse on synthetic mixes, which is expected since MixBench's labels are clean and its stems come from the library. Combining both (realm) matches the library stems on both sets; no gain over stem3m. Caveat: ChapterBench is one test set of 9 labels from 30 videos, and the real windows carry machine labels. Gold-2 and the held-out clips were not re-checked for these four models.

## Gold-2 check of all ten models (2026-12-09)

Alosh's 206 gold labels (144 recordings), macro AP, mean of 2 seeds; paired bootstrap over recordings vs ctrl (full scores: `docs/stems_gold2_scores_2026-12-09.json`).

| model | vocal | physical | physical diff vs ctrl [95 % CI] |
|---|---|---|---|
| ctrl | 0.698 | 0.426 | |
| stem3m (library stems) | 0.708 | 0.464 | +0.039 [-0.022, +0.091] |
| gapm (gap windows) | 0.690 | 0.492 | +0.066 [-0.005, +0.105] |
| realm (library + real) | 0.688 | 0.455 | +0.029 [-0.040, +0.090] |
| realonly (real only) | 0.672 | 0.472 | +0.046 [-0.027, +0.094] |

Vocal: realonly is -0.026 [-0.052, +0.009] vs ctrl and -0.035 [-0.057, -0.005] vs stem3m (the only clearly negative vocal result). Control seed noise on physical: 0.011.

Reading: every non-control arm is +0.03 to +0.07 on physical, none separable from zero, and the order differs from MixBench / ChapterBench (gap windows come out highest here though they were null on both synthetic and chapter sets). Gold-2 has 206 clips, so its intervals are wide. No arm is adopted: real-only stems lose vocal AP, and nothing beats the others reliably across all three yardsticks.

## Idea 3: harder, more varied mixes (2026-12-09/10)

`MixConfig.hard` (trainer flag `--stem-hard`; default mixes unchanged, checked sample-for-sample on 20 seeds): 1-5 sounds, voice up to 24 dB louder than the sound, sounds down to -20 dB relative, per-sound room reverb / spectral tilt / slow level drift (p 0.5), look-alike sounds from the same family layered together (p 0.3). Two recipes, two seeds each, stem share 0.25: `hardm` = library stems, `hardmr` = library + real windows.

| model (mean of 2 seeds) | MixBench multi | MixBench single | ChapterBench | gold-2 vocal | gold-2 physical |
|---|---|---|---|---|---|
| ctrl | 0.249 | 0.167 | 0.371 | 0.698 | 0.425 |
| stem3m (plain mixes) | 0.308 | 0.205 | 0.399 | 0.708 | 0.464 |
| realm (plain, + real) | 0.316 | 0.214 | 0.395 | 0.688 | 0.454 |
| hardm | 0.313 | 0.199 | 0.381 | 0.692 | 0.473 |
| hardmr | 0.302 | 0.192 | 0.401 | 0.700 | 0.442 |

hardm vs stem3m: MixBench +0.004 / -0.006 (null), ChapterBench -0.019 [-0.036, -0.002], gold physical +0.009 [-0.027, +0.030]. hardmr vs realm: MixBench -0.013 / -0.021 (worse, plain-mix benchmark), ChapterBench +0.006, gold physical -0.013, all within noise. Seed noise ~0.01-0.017.

Reading: harder mixes give no reliable gain on any yardstick. hardm is slightly worse than plain stems on real chapters; hardmr is indistinguishable from realm. Mix difficulty is not what limits the stems gain. MixBench uses plain mixes, so its slight drop for hardmr is expected and not evidence against hard mixes.

## Creator chapter windows as stems (2026-12-10)

Creators of the 44 ranked channels gave permission (user-stated, by phone). `scripts/stem_chap_stems.py` cuts creator-titled chapters (110 videos, 31 channels, ChapterBench's 30 videos and all held-out videos excluded) into 2,325 ten-second windows, labels each with its chapter-title sound, and drops windows where ctrl_mb_s0 hears voice (max vocal prob > 0.25): 1,330 stems from 96 videos (mic touching 462, sticky 205, scratching 174, brushing 147, liquid 84, tapping 82, crinkling 71, cutting 67, spraying 38). Two recipes, two seeds, stem share 0.25: `chapm` = library stems + chapter stems, `chapx` = library + real windows + chapter stems.

| model (mean of 2 seeds) | MixBench multi | MixBench single | ChapterBench (all) | ChapterBench (unseen channels) | gold-2 vocal | gold-2 physical |
|---|---|---|---|---|---|---|
| ctrl | 0.249 | 0.168 | 0.371 | 0.448 | 0.698 | 0.426 |
| stem3m (library) | 0.309 | 0.205 | 0.399 | 0.460 | 0.708 | 0.464 |
| realm (library + real) | 0.316 | 0.214 | 0.396 | 0.470 | 0.688 | 0.455 |
| realonly (real only) | 0.279 | 0.185 | 0.415 | 0.505 | 0.672 | 0.472 |
| chapm (library + chapters) | 0.286 | 0.176 | 0.372 | 0.422 | 0.706 | 0.471 |
| chapx (library + real + chapters) | 0.315 | 0.209 | 0.406 | 0.466 | 0.694 | 0.447 |

"Unseen channels" drops the 15 ChapterBench channels that also supplied training chapters (496 of 1,114 windows left).

Paired: chapm vs stem3m MixBench -0.023 [-0.031, -0.014] / -0.028 [-0.052, -0.017], ChapterBench -0.027 [-0.047, -0.003] (unseen channels -0.038 [-0.075, +0.007]), gold physical +0.007 [-0.039, +0.051]. chapx vs realm: MixBench -0.001 / -0.005, ChapterBench +0.010 [-0.009, +0.028] (unseen -0.005), gold physical -0.008 [-0.044, +0.016]. chapm vs realonly on ChapterBench (unseen): -0.083 [-0.113, -0.034].

Reading: creator chapters do not help, and adding them to the library stems (chapm) makes the model worse on both MixBench and ChapterBench, even on chapters from the same creators. A chapter title names the headline sound, but a 10 s window inside it often holds other sounds too (a "sticky notes / scribbling" chapter also has paper and tapping), so as single-label stems they teach wrong negatives. When the real windows are present (chapx) the chapters change nothing. The machine-screened real windows (realonly) remain the best source for real audio. Nothing adopted.

## Freesound pull 1 as stems (2026-12-10)

`scripts/acquire_freesound.py` (CC0 / CC-BY only, ids already in our data skipped): 1,972 new clips for tapping, scratching, liquid, microphone touching, fabric rustling. Six ids that are also external-check (FSD50K) or MixBench clips were dropped. `scripts/stem_fs_stems.py` screens with ctrl_mb_s0: voice in the first 10 s (max vocal prob > 0.25) drops 917, the bottom quarter per label by query-label score drops off-topic hits; 786 stems left (fabric 205, tapping 199, scratching 152, mic touching 128, liquid 102). `fsm` = library + Freesound, `fsx` = library + real windows + Freesound; two seeds each. The research server lost power during fsm_s1 (Kernel-Power 41, no driver errors); fsm_s1 and fsx_s1 were retrained from scratch.

| model (mean of 2 seeds) | MixBench multi | MixBench single | ChapterBench | ChapterBench (unseen channels) | gold-2 vocal | gold-2 physical |
|---|---|---|---|---|---|---|
| ctrl | 0.249 | 0.167 | 0.371 | 0.448 | 0.698 | 0.425 |
| stem3m (library) | 0.308 | 0.205 | 0.399 | 0.460 | 0.708 | 0.464 |
| realm (library + real) | 0.316 | 0.214 | 0.395 | 0.470 | 0.688 | 0.454 |
| fsm (library + Freesound) | 0.298 | 0.188 | 0.387 | 0.459 | 0.698 | 0.476 |
| fsx (library + real + Freesound) | 0.314 | 0.211 | 0.404 | 0.474 | 0.696 | 0.472 |

Paired: fsm vs stem3m MixBench -0.010 [-0.019, -0.002] / -0.016 [-0.030, -0.008], ChapterBench -0.011 [-0.030, +0.002], gold physical +0.012 [-0.031, +0.041]. fsx vs realm: every difference within ±0.02 and every interval spans zero (gold physical +0.018 [-0.024, +0.042]).

Reading: seed 0 of fsm was the best single model on all three sets (MixBench 0.325, ChapterBench 0.408, gold physical 0.490), but seed 1 came in at 0.272 / 0.367 / 0.462, so the two-seed mean is no better than library stems alone. Freesound stems for these five classes add nothing measurable. Seed-to-seed spread for fsm (0.05 on MixBench) is the largest seen so far; single-seed results should not be acted on.

## Freesound pull 2 (2026-12-10/11)

2,153 more CC0 / CC-BY clips for brushing 600, cutting 600, paper rustling 426, spraying 368, sticky 152, crinkling 7 (4,395 search hits were already in our data, which is why crinkling and sticky are thin). Two ids also in the external check / MixBench dropped. Same screen as pull 1: 1,126 stems (brushing 345, cutting 256, paper 249, spraying 193, sticky 79, crinkling 4). `fs2m` = library + pull 2, `fsallm` = library + pull 1 + pull 2; two seeds each (the two seeds agreed within 0.007 on every set this time).

| model (mean of 2 seeds) | MixBench multi | MixBench single | ChapterBench | ChapterBench (unseen channels) | gold-2 vocal | gold-2 physical |
|---|---|---|---|---|---|---|
| ctrl | 0.249 | 0.167 | 0.371 | 0.448 | 0.698 | 0.425 |
| stem3m (library) | 0.308 | 0.205 | 0.399 | 0.460 | 0.708 | 0.464 |
| fsm (library + pull 1) | 0.298 | 0.188 | 0.387 | 0.459 | 0.698 | 0.476 |
| fs2m (library + pull 2) | 0.304 | 0.204 | 0.381 | 0.440 | 0.692 | 0.456 |
| fsallm (library + both pulls) | 0.306 | 0.207 | 0.390 | 0.448 | 0.691 | 0.491 |

Paired vs stem3m: fs2m MixBench -0.004 / 0.000, ChapterBench -0.018 [-0.034, -0.004], gold physical -0.008; fsallm MixBench -0.002 / +0.002, ChapterBench -0.009 [-0.030, +0.007], gold physical +0.027 [-0.008, +0.057], gold vocal -0.016 [-0.038, +0.008]. Versus ctrl, fsallm is the first arm whose gold-physical interval clears zero: +0.066 [+0.002, +0.120].

Reading: Freesound adds nothing over the library stems on synthetic mixes and slightly hurts on real chapters (pull 2 alone significantly). Both pulls together give the highest gold-physical score of any arm, but the gain over library stems alone is not separable from zero and comes with a small vocal dip. Freesound line closed: more open-licence clips of the same kind are not what limits physical-sound accuracy.
