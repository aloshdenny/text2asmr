## speech/ (DeepASMR English, for the T2A voice model and the vocal classes)

Private. **Licence: CC BY-NC 4.0** (Leying/DeepASMR-dataset annotations and release); the source media are public
videos whose rights remain with the original creators. Every manifest row carries this licence string. Non-commercial
research use only; do not make this repo public or redistribute the audio.

### Layout

| path | what |
|---|---|
| `speech/manifest.jsonl` | one row per utterance window (fields below) |
| `speech/en/audio/en-XXXXX.tar` | Ogg Opus windows (24 kHz mono, 40 kbps), one tar per DeepASMR parquet shard; `path` = `<tar>#<member>` |
| `speech/en/t3/shard_*.pt` | T3 training rows built from the windows (S3 speech tokens, 96-token prompt, speaker embedding, tagged text) |
| `speech/en/packs.jsonl` | which windows make up each T3 row, with its tagged text |
| `speech/screen_episodes.jsonl` | content screen per episode: utterances, kept, hit counts, sexual terms, removed per rule |
| `speech/summary.json` | counts, screen totals, delivery method and its agreement with the episode titles, T3 stats |

Manifest row: `path, source, source_id (DeepASMR audio path), speaker, lang, text, ontology_ids, legacy_labels,
licence, uid, episode, src_path, dur, voiced_frac, voice_db, vnr_db, pauses, split`.
`split` is `eval` for the two held-out speakers (dust_and_grace_asmr, frivolousfox_asmr), `train` otherwise.

Windows are single DeepASMR utterances of 2-20 s, as released (DeepASMR cuts them tight; no stitched 40 s spans here).
Filter on `dur` for shorter clips (`dur <= 10` keeps WINDOWS_LE10).

### Content screen (before anything was stored)

Run on all ENGLISH_UTTS English utterances (926 episodes) with the 2026-11-01 `content_filter` / `screen_transcripts`
terms (minor-coded material: BLOCK, TERMS, AGES, PARENT_INCEST), in this order:

1. **title**: `content_filter.blocked_title` on the episode title blocks the whole episode.
2. **co-occurrence**: an episode with any sexual-content term anywhere (a deliberately broad lexicon, in
   `scripts/screen_deepasmr.py`) and any minor-coded hit anywhere is dropped whole.
3. **utterance**: elsewhere each minor-coded hit utterance is dropped together with 2 neighbours on each side.

SCREEN_TABLE

Screened-out audio was never encoded or uploaded. Per-episode counts and the rule that removed each utterance are in
`speech/screen_episodes.jsonl`.

### Delivery tags (`ontology_ids`)

One tag per window from two cheap acoustic measures (no model):

- **voiced fraction**: share of 40 ms speech frames (within 30 dB of the window's p95 level) whose normalised
  autocorrelation peak over 70-400 Hz is at least 0.45. Against librosa pYIN on 300 windows: r = 0.74.
- **whispering** if the voiced fraction is below 0.45.
- **normal_speech** if voiced and at least 6 dB louder than that speaker's median voiced level.
- **soft_speech** for the other voiced windows.

Loudness is relative to each speaker because mic gain differs by channel (the "Soft Spoken" episodes are louder in
absolute terms than the rest). `legacy_labels`: whispering → "whispering", soft / normal → "normal speech".

DELIVERY_TABLE

### T3 rows

Consecutive kept utterances of one episode packed to 2-20 s. DeepASMR gives no timings, and about half its utterances
end inside the word's decay, so the pauses are built, not found:

- A pack ends only on a clean end (last 60 ms at least 15 dB under the voice), with 0.3 s of quiet before the stop
  token, and starts with 0.12 s of quiet.
- After a clean sentence end, 40% of joins get a tagged pause of 1-3 s, written as `[pause Ns]` (T2A v1's format) and
  filled with near-silence tokens; other clean ends get 0.15-0.45 s untagged; cut ends are joined directly.
- A pause of 0.7 s or more inside an utterance is tagged at the nearest punctuation mark; utterances where no mark is
  close are left out of the packs.
- Windows with a voice-to-noise ratio under 25 dB stay in the manifest but not in the T3 rows.

T3_TABLE

Built by `scripts/ingest_deepasmr.py` and `scripts/finalize_deepasmr.py` (text2asmr repo, branch
claude/v9-base-voice-9e9a13).
