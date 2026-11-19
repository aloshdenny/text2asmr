# Stems phase 1: inventory, open data, recording list, mixer (2026-11-19)

The goal is training data whose labels and start/end times are exactly known. Clean single-sound recordings ("stems")
are layered with voice beds into 10 s mixes (`scripts/stem_mixer.py`).

## How a clip qualified as a stem

**Our pools** (`scripts/stem_inventory.py`, run on the research server; 103,294 pool clips). A clip qualifies in three
steps:

1. **One sound by the labels.** The source of the labels decides the test:
   - People's labels (`humans_v86`, 795 clips): at least half the people ticked one sound, and nobody ticked
     whispering, speech or any other sound. Room tone is allowed.
   - Fused labels only (`fused_v86`, 22,262 clips): fused P ≥ 0.9 for one sound, ≤ 0.1 for every other label, and
     speech ≤ 0.05.
   - Freesound pool (1,933 clips after its `train_exclude.txt`): the uploader's own category is the sound. A clip is
     rejected if CLAP v8 hears another sound at ≥ 0.7 or speech at ≥ 0.3.
2. **Voice detector.** Silero VAD finds ≤ 0.3 s of speech in the clip. Mouth and breath clips (kissing, oral sounds,
   breathing, moaning) are kept and flagged, because VAD fires on moans and breaths.
3. **Leaf.** The v9s leaf head picks the leaf among the leaves of that legacy label. **This leaf is a model's guess and
   it is weak:** the median score is 0.73 and a quarter of clips score below 0.2. For example, most Freesound
   "brushing" clips came out as combing.

Result: 2,265 stems, of which 1,246 are cleared Freesound clips (CC0 815, CC-BY 431). The other 1,019 are creators'
clips (soundgasm and YouTube) that need consent. Stems from people's held-out recordings are counted but never used.
Files on the server: `D:/t2a/stems/stems_pool.jsonl`, `voices_pool.jsonl` (846 voice beds) and `inventory_pool.json`.

**Open data** (`scripts/stem_open_manifest.py` over `aoxo/t2a-base-ds` events/). A clip qualifies when every source
label on it maps to the same leaf, ignoring room labels. 16,358 stem rows:
- FSD50K CC0: 3,175
- FSD50K CC-BY: 2,848
- FSD50K non-commercial: 1,115
- AudioSet, research only: 9,220

FSD50K clips that are in the external check (`gate_ext48`) are dropped. AudioSet labels are clip-level ("somewhere in
these 10 s"), so AudioSet rows are candidates only.

**Not counted as stems:**
- `asmr-yt-chapters`: about 1,300 h of no-talking single-trigger videos. Every one is a creator's recording.
- `t2a-mommy` and `t2a-daddy`: creators' recordings.
- `gate_ext48`: the external held-out check.
- Alosh's gold-2 clips: the yardstick.

## Licences of the sources

| source | licence | usable for |
|---|---|---|
| FSD50K | per clip: CC0 / CC-BY / CC-BY-NC / Sampling+ | CC0, CC-BY: anything (CC-BY with credit) |
| Freesound pool (ours) | per clip, recorded in `pool_freesound/pool.jsonl` | CC0, CC-BY |
| VocalSound | CC BY-SA 4.0 | laughing, sighing |
| VocalSet | CC BY 4.0 | soft singing |
| ESC-10 subset of ESC-50 | CC BY | rain, fire (40 each) |
| ESC-50 (the rest) | CC BY-NC 3.0 | research only |
| AudioSet, including strong labels | labels CC BY 4.0; audio stays with YouTube uploaders | research only |
| Nonspeech7k | CC BY-NC-SA 4.0 | research only |
| Expresso | CC BY-NC 4.0 | research only |
| DeepASMR-NSpeech | annotations CC BY-NC 4.0; audio not licensed (YouTube creators) | not usable |
| HF "asmr" datasets (cmeraki, DownFlow, OOPPEENN, ...) | none, or a tag that does not cover scraped audio | not usable |
| WavCaps, BBC Sound Effects | academic or non-commercial only | research only |

## Inventory per leaf

"Cleared" means CC0, CC-BY or CC-BY-SA, or our own recordings. The gap is measured against a target of 100 cleared
stems per leaf. Pool counts are training-split stems.

| leaf | legacy | Alosh gold hits | our pool: cleared (Freesound CC0/BY) | our pool: creators' clips | FSD50K CC0/BY | other cleared | research / NC only (AudioSet, FSD NC) | Freesound CC0 search hits (unchecked) | gap to 100 cleared |
|---|---|---|---|---|---|---|---|---|---|
| whispering | whispering | 24 | 0 | 0 | 143 |  | 335 |  | none |
| soft_speech | normal speech | 18 | 0 | 0 | 0 |  | 0 |  | n/a: voice beds (speech is laid under stems, not a stem) |
| normal_speech | normal speech | 36 | 0 | 0 | 0 |  | 0 |  | n/a: voice beds (speech is laid under stems, not a stem) |
| humming | something else | 0 | 0 | 0 | 0 |  | 70 | 2,801 (mostly machine hum) | 100 |
| singing_soft | something else | 0 | 0 | 0 | 120 | VocalSet 10 h (CC BY) | 164 |  | none |
| laughing | something else | 13 | 0 | 0 | 631 | VocalSound ~3.5k (CC BY-SA) | 252 |  | none |
| breathing | breathing | 5 | 0 | 57 | 281 |  | 128 |  | none |
| sighing | breathing | 0 | 0 | 5 | 31 | VocalSound ~3.5k (CC BY-SA) | 100 |  | none |
| heavy_breathing | breathing | 4 | 0 | 2 | 38 |  | 75 |  | 62 |
| moaning | moaning | 42 | 0 | 24 | 0 |  | 130 | 763 | 100 |
| kissing | kissing | 49 | 0 | 16 | 0 |  | 0 | 152 | 100 |
| lip_smacking | oral sounds | 7 | 0 | 0 | 0 |  | 0 | 34 | 100 |
| tongue_clicking | oral sounds | 7 | 0 | 17 | 0 |  | 0 | 52 | 100 |
| wet_mouth | oral sounds | 27 | 0 | 0 | 0 |  | 0 | 68 | 100 |
| licking_sucking | oral sounds | 0 | 0 | 0 | 0 |  | 0 | 220 | 100 |
| chewing | oral sounds | 0 | 0 | 11 | 145 |  | 414 |  | none |
| drinking | oral sounds | 0 | 0 | 0 | 0 |  | 2 | 265 slurp / 280 swallow | 100 |
| crunching_food | oral sounds | 0 | 0 | 0 | 0 |  | 82 | n/a | 100 |
| tapping | tapping | 7 | 0 | 160 | 299 |  | 212 |  | none |
| nail_tapping | tapping | 3 | 0 | 1 | 0 |  | 0 | 36 | 100 |
| scratching | scratching | 7 | 0 | 53 | 0 |  | 42 | n/a | 100 |
| rubbing | something else | 1 | 0 | 0 | 0 |  | 309 | n/a | 100 |
| clicking | tapping | 7 | 0 | 0 | 173 |  | 537 |  | none |
| typing | tapping | 2 | 0 | 18 | 202 |  | 705 |  | none |
| writing | scratching | 3 | 0 | 28 | 204 |  | 232 |  | none |
| crinkling | crinkling | 9 | 248 | 196 | 155 |  | 305 |  | none |
| paper | paper rustling | 2 | 96 | 11 | 0 |  | 685 | 452 page turn | 4 |
| fabric | fabric rustling | 1 | 0 | 43 | 0 |  | 0 | 309 | 100 |
| sticky | sticky | 0 | 116 | 1 | 185 |  | 154 |  | none |
| squishing | sticky | 7 | 85 | 8 | 0 |  | 52 | 424 slime / 984 squelch | 15 |
| popping | something else | 1 | 0 | 0 | 0 |  | 0 | 105 | 100 |
| crackling | something else | 7 | 0 | 0 | 184 |  | 541 |  | none |
| zipper | something else | 0 | 0 | 0 | 229 |  | 119 |  | none |
| velcro | something else | 0 | 0 | 0 | 0 |  | 0 | 93 | 100 |
| brushing | brushing | 3 | 61 | 0 | 0 |  | 0 | 60 | 39 |
| combing | brushing | 1 | 154 | 22 | 0 |  | 0 | 32 | none |
| cutting | cutting | 6 | 208 | 7 | 94 |  | 86 |  | none |
| spraying | spraying | 5 | 278 | 3 | 0 |  | 483 |  | none |
| pouring | liquid | 0 | 0 | 2 | 24 |  | 365 |  | 76 |
| water | liquid | 3 | 0 | 24 | 617 |  | 98 |  | none |
| bubbling | liquid | 3 | 0 | 2 | 58 |  | 74 |  | 42 |
| lotion | liquid | 1 | 0 | 0 | 0 |  | 52 | 23 | 100 |
| mic_touching | microphone touching | 18 | 0 | 6 | 0 |  | 0 | 49 | 100 |
| mic_brushing | microphone touching | 22 | 0 | 0 | 0 |  | 0 | 91 | 100 |
| mic_scratching | microphone touching | 7 | 0 | 0 | 0 |  | 0 | 68 | 100 |
| mic_cover | microphone touching | 6 | 0 | 0 | 0 |  | 0 | 23 | 100 |
| rain | something else | 0 | 0 | 0 | 199 | ESC-10 40 (CC BY) | 472 |  | none |
| fire | something else | 0 | 0 | 0 | 269 | ESC-10 40 (CC BY) | 400 |  | none |
| white_noise | something else | 1 | 0 | 0 | 45 |  | 694 |  | 55 |
| nature | something else | 0 | 0 | 0 | 817 |  | 111 |  | none |
| background_music | background music | 0 | 0 | 28 | 0 |  | 0 |  | n/a: not used as a stem (music beds later, if wanted) |
| silence | silence / room tone | 0 | 0 | 0 | 0 |  | 671 | 1,808 room tone | 100 |
| other | something else | 49 | 0 | 0 | 0 |  | 0 |  | n/a: catch-all, not a stem |
| finger_flicking_snapping | something else | 0 | 0 | 0 | 0 |  | 0 | 360 snap / 37 flick | 100 |
| comb_card_riffling | something else | 0 | 0 | 0 | 0 |  | 0 | 71 / 34 | 100 |
| sex_slapping_intercourse | something else | 0 | 0 | 0 | 0 |  | 0 | 42 skin slap | 100 |
| wet_sounds_fingering_stroking | something else | 0 | 0 | 0 | 0 |  | 0 | 984 squelch | 100 |
| vibrator | something else | 0 | 0 | 0 | 0 |  | 0 | 1,299 (mostly phones) | 100 |
| gagging_oral_sex | something else | 0 | 0 | 0 | 0 |  | 0 | 50 | 100 |

## Recording list for Alosh

How to record:
- One sound per file, with no talking.
- 48 kHz, 24-bit WAV, on the mic used for ASMR. Binaural is fine: we fold it to mono.
- No noise reduction, EQ or compression.
- Start each file with 2 s of silence, then 20–60 s of the sound.
- Vary distance (touching the mic, about 5 cm, about 20 cm), force (barely audible to firm) and object.
- Peaks around −6 dBFS.
- Name files `<leaf>__<object>__<take>.wav`, for example `mic_brushing__fluffy_brush__03.wav`.

"100 clips" is about 12–15 minutes of material, because we cut each take into 5–10 s clips.

**Tier 1.** He hears these often in his gold labels, and no cleared source exists:

| leaf | clips | a good recording |
|---|---|---|
| mic_brushing | 100 | soft makeup or fluffy brushes and a dry paintbrush swept over the mic grille and the foam, slow and fast |
| mic_touching | 100 | fingertips tapping, pressing, rubbing and gripping the mic body or grille, including the muffled handling thumps |
| kissing | 100 | close kisses: single pecks, series, soft and wet, at 2–20 cm, with no moans or words |
| wet_mouth | 100 | saliva and tongue "mouth sounds" right at the mic, the ASMR kind |
| mic_scratching | 60 | fingernails scratching the grille, the foam and the mic body |
| mic_cover | 60 | a foam windscreen or fluffy cover being put on, squeezed and rubbed, plus silicone ear covers |
| lip_smacking | 60 | lips parting and smacking, without the tongue |
| tongue_clicking | 60 | tongue clicks and clucks, slow and rapid |
| finger_flicking_snapping | 60 | rapid finger flicks ("fillips", "clocking it") near the mic, plus some snaps |
| comb_card_riffling | 60 | a fingertip run along a comb's teeth (fine and coarse), and riffling or shuffling a deck of cards |
| nail_tapping | 60 | nails tapping plastic, glass, wood and a phone case, slow and rapid |

**Tier 2.** Quick to record. Freesound may cover some of these, but checking it takes longer than recording:

| leaf | clips | a good recording |
|---|---|---|
| fabric | 40 | close-mic cloth rustling: cotton, a jacket, a blanket |
| velcro | 40 | slow and fast velcro pulls |
| popping | 40 | bubble wrap: single pops and runs |
| lotion | 40 | lotion or oil rubbed between wet hands |
| licking_sucking | 40 | a lollipop or a finger, without the voice |
| drinking | 40 | sips, gulps and swallows |
| crunching_food | 40 | crisps and raw carrot, close |
| rubbing | 40 | dry hands rubbing together and on skin |
| brushing | 40 | a makeup brush on skin or fabric, and a hairbrush through hair, away from the mic |
| silence | 1 take, about 5 min | the quiet room on the same mic: room tone, also used as noise beds |

**Tier 3, adult, optional:**

| leaf | clips | a good recording |
|---|---|---|
| sex_slapping_intercourse | 40 | rhythmic skin slaps |
| wet_sounds_fingering_stroking | 40 | lubricant worked in the hands |
| vibrator | 40 | buzzing in the air and against fabric and surfaces |

Gagging and moaning are vocal sounds, so they need consenting voice performers rather than foley. Moaning is the
second most common sound in his gold labels (42 hits), so it is worth a separate ask.

## Mixer and trainer hook

- `scripts/stem_mixer.py` builds each mix as follows:
  - 1–4 sounds from different leaves.
  - Each sound is either an event (0.3–3 s) or a bed (3–10 s), at a random start.
  - Levels run 0 to −15 dB below the loudest sound.
  - With probability 0.5 a voice bed goes under them, with the sound at −12 to +6 dB against the voice (the same range
    as `--voice-mix`).
  - Optional pink-noise floor; the mix is set to −35 to −20 dBFS.
  - Spans come from each source's own envelope after placement, in ASMR Board's `[{label, start_ms, end_ms, lane}]`
    shape, plus leaf, source and licence. The Board itself keeps at most 6 spans, one per lane. Voice spans are marked
    `approx`.
  - `--write-sources` also writes each placed source track, for separation training later.
- `train_clap_v8.py --stems <jsonl...> --stem-share 0.25 [--stem-licences ...]` takes a share of each batch as fresh
  mixes. The voice beds are the same voices `--voice-mix` uses. Stems from people's held-out recordings never enter.
  With `--stem-share 0` the run is unchanged.

## Step 5 (not started)

- The planned runs are `stem_s0` and `stem_s1`: `mix_s0` and `mix_s1`'s exact arguments plus
  `--stems D:/t2a/stems/stems_pool.jsonl D:/t2a/stems/stems_open.jsonl --stem-share 0.25`. They will be scored with
  `data/gold/gemini/score229.py` against Alosh's labels.
- **Blocker:** D: has 0.12 GB free and C: has 0.01 GB. A run saves about 0.62 GB per checkpoint, and the open stems need
  about 0.4 GB, so we need about 2 GB free on D:.
