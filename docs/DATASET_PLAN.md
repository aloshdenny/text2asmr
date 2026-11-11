# T2A conversation + story dataset plan

Status, 2026-11-11:
- **Plan:** this document.
- **Text side:** being built on the Windows laptop (`dataset/t2a_text/`, §6.4). The pilot is done and validated
  (§6.4). The full creator-corpus text run is in progress.
- **Not done:** no audio has been rendered, nothing trained, nothing uploaded.

Numbers carry a source tag in brackets; the key is in §9. **est.** marks my estimate, to be replaced by a pilot
measurement. **[pilot]** marks a number measured by the text build in §6.4.

> **Two findings to act on before anything else** [mac-r §6–7]:
> - `aoxo/t2a-mommy` and `aoxo/t2a-daddy` are **public and ungated, with `apache-2.0` dataset cards**. That
>   covers ~1.7 TB of creators' adult audio that the project does not hold rights to.
> - The GitHub repo `aloshdenny/text2asmr` is **public (MIT)**. It includes the content-screen code.
>
> Both contradict the brief, which calls them private. Changing visibility is Alosh's call (D15).

---

## 1. Summary

**What we build:** one record format and one pipeline that produces *paired* examples for two modes, each
labelled `sfw` or `nsfw`, adults only:

| Mode | Input (sending end) | Response (receiving end) | Trains |
|---|---|---|---|
| **Story / scene** | a short user prompt ("cozy rainy-night story, sfw") | a long-form script with ontology tags + its audio | an LLM script writer (prompt -> tagged script) and T3 (tagged script -> audio) |
| **Duplex call** | a caller's audio stream (speech, silences, interruptions) | companion audio on its own channel, word-aligned, with backchannels / laughs / sighs / overlap | a Moshi LoRA (stereo: left = companion, right = caller) [moshi-ft] |

**The core idea:** we already own the hardest part of the receiving end — ~14k h of real, human-performed
intimate speech with word timings and gap tags [GEN2 §1]. So for both modes we **build the sending end
backwards from real performances** wherever we can, instead of generating responses from scratch:

- *Story:* write the prompt **for** an existing performance (instruction back-translation, as in Humpback /
  Suri / gutenberg-dpo [lit]). The response is the real script + tags + real audio. Generated scripts (SFW
  only) are a second, smaller source.
- *Call:* keep the **real human caller side** of real two-person conversations and re-voice the other side in
  one synthetic companion voice (the pilot in `call/pilot/`), then add an "intimate" layer by turning
  performer monologues (which already address "you") into calls with short inserted caller turns.

**Order:**
1. **Stage 0 (week 1):** freeze the record schema and tag format v1; one shared text screen applied at every
   entry point; licence decision (research-only vs commercial).
2. **Stage 1 (weeks 1–3): story pilot**, 200 SFW + 200 NSFW pairs, mostly from existing performances.
3. **Stage 2 (weeks 2–5): call pilot**, finish the 110-conversation Seamless pilot, then a 20 h Moshi LoRA
   smoke run.
4. **Stage 3: scale** whichever pilot passes its gates (§7), with human A/B on the ASMR Board.

**Biggest risks:**
- **Rights.**
  - Creator recordings carry no licence [README License].
  - Seamless, DeepASMR and Expresso are non-commercial.
  - Fisher needs LDC for-profit membership [call-r].
- **Policy.** Claude and Gemini policies bar *generating* sexually explicit text whatever the filter
  settings [story-r §3]. NSFW **responses must therefore come from real human-performed scripts**, never
  from a frontier LLM.

---

## 2. What we have (inventory)

Receiving end = performed speech the companion should sound like. Sending end = prompts / caller speech.
Pairs = input matched to its correct response.

| Asset | Where | Size | Ends | SFW/NSFW | Transcript / tags | Rights |
|---|---|---|---|---|---|---|
| `t2a-mommy` (F) | HF `aoxo/t2a-mommy`, **public**, 947 GB, 3,360 creator folders [mac-r §6] | 63,021 transcripts [pilot index]; median 13.3 min, 49.8 % speech [README l.9] | receiving | mostly NSFW; **no per-recording label** (`clips.nsfw` = title lacks "sfw") [onto-r §1] | `<file>.json` = words + silences only (no title, no tags) [pilot]; gap labels in `labels/qwen3omni*.jsonl` [pilot] | creators' own terms; card says apache-2.0 [mac-r §6] |
| `t2a-daddy` (M) | HF `aoxo/t2a-daddy`, **public**, 761 GB, 3,369 folders [mac-r §6] | 54,838 transcripts [pilot index] | receiving | same | same | same |
| both: titles, tags, screens [pilot] | file names | 120,397 recordings: 71,352 titled (the slug is the title), 49,045 hash-named (no title); 52,772 have Qwen gap labels; title screen blocks 2,190 | prompts (titles) | 1,355 titles say SFW (2 %) | Qwen labels per gap clip, legacy vocabulary (whispering 58 %, normal speech 17 %, breathing 9 %, mouth sounds 7 %, kissing 4 %, moaning 3 % in a 300k-row sample) | — |
| mommy + daddy | — | ~29k h audio, ~14k h speech; ~6,000–6,600 creators [GEN2 §1, §4; CARD] | receiving + **titles = weak prompts** | — | whispering 6.6M, breathing 1.15M, oral ~1.2M, moaning 0.47M labelled clips [GEN2 §1] | per creator; GWA script offers often bar monetisation [story-r §2] |
| AudioSet + FSD50K events | HF `aoxo/t2a-base-ds/events` | 34,301 clips -> 53 leaves (brief); ≤1,500/leaf [build_base_events.py] | tag training/eval | SFW; child/baby classes excluded [onto README] | human labels | AudioSet research use; FSD50K mixed incl. CC-BY-NC [build_base_events.py l.41] |
| DeepASMR speech | HF `aoxo/t2a-base-ds/speech` | DeepASMR-DB 670 h EN+ZH, 35 speakers (EN subset size not documented) [BEAT l.3] | receiving (SFW readings) | SFW | delivery + pause tags, no event tags [finalize_deepasmr.py] | **CC-BY-NC 4.0** |
| YouTube whisper ASMR | `gs://superfloat-t2a-whisper/{audio,align}` | 702 m4a (22.2 GB), 398 word alignments [mac-r §5] | receiving (SFW) + **titles = prompts** | SFW (0.7 % of gaps carry an nsfw-hint leaf) [inv-r §6] | Gemini v2.1 leaf per gap: 26,735 gaps; fused 26,420 = 11 % strong / 38 % medium / 52 % review [mac-r §5]; Gemini ledger $174.11 of $400 cap [mac-r §1] | YouTube uploaders'; no licence |
| Seamless call subset | `gs://…/call/seamless/` | 109 pairs on GCS (218 wav + json; 110 planned): romantic 55, friends 52, siblings 2, familiar 1 [mac-r §4–5]; median 172 s each [pilot] | **both ends, real** | SFW (lab, face-to-face) | per-participant word timing + VAD; **no laughter / non-speech tokens** [pilot] | **CC-BY-NC 4.0** [call-r §1] |
| Call pilot | `call_build_pilot.py` / `call_align.py` (t2a-v2) | **0 conversations exported**; `gs://…/call/pilot/` empty [mac-r §3–5] | caller real + companion re-voiced (built-in Chatterbox voice + `t2a-v2-edges`, tempo-fit 0.85–1.2, moshi-finetune layout) [mac-r §3] | SFW | — | inherits Seamless NC |
| Story renders | Mac `~/t2a_local/story_any` | not counted | response audio (synthetic) | both | `generate_t2a_v1.py` phrase mode | ours |
| ASMR Board | asmrboard.vercel.app (Supabase) | 6 s clips, 3 votes, ~10 % hidden controls; batch `2026-11-ytwg-a` = 298 gaps [backend README; brief] | human labels + future A/B | per-user SFW/NSFW pref | — | ours |
| T3 adapters | HF `aoxo/text2asmr-t2a-v2-edges` etc. (private) [mac-r §6] | v1: 881,646 windows / 1,931 h [CARD]. v2-edges: WER 0.039 on 30 s takes, with spans cut 0.2 s inside pauses [mac-r §1] | renderer | — | — | private |

**Measured quality bars to build on** [mac-r §1]:
- **Rendering.** Phrase mode gives WER 0.000–0.026. The model never breathes on cue, so real breath clips are
  mixed in.
- **Whisper references.** The "whisper" references are only half-whispered (voiced share 0.41).
- **Tagging at leaf level** against AudioSet/FSD50K humans:

  | Labeller | Top-1 correct |
  |---|---|
  | Gemini 3 Flash | 29 % |
  | CLAP v9-base | 60 % |
  | Both agree | 85 % |

  So fused tiers, not raw Gemini, go into records.
- **Blocklists today:**
  - 6,862 recordings in `blocked_recordings.txt` (2026-11-01, "minor-coded only");
  - 46,509 transcript-screen rows [pilot copy].

**What is covered:**
- **Story receiving end, both registers.** Real performed long-form monologues, word-timed and gap-tagged
  (NSFW-heavy from the creator corpora, SFW from YouTube and DeepASMR).

**What is missing:**
1. Story prompts. We only have titles. No prompt -> script pairs exist.
2. Any SFW long-form *story* text with a narrative arc. YouTube ASMR is mostly roleplay or trigger-focused.
3. Caller speech for intimate or NSFW calls. None exists, and no open dataset has it [call-r §5].
4. Two-channel conversation audio we may use commercially.
5. The voices are not yet consistent. Inference refs are creators' clips "not licensed for reuse" [inv-r §2].
6. Measured quality. T3 WER, event fidelity and listening tests are still "in progress" [CARD].

---

## 3. Tag grammar v1 (one format, both modes)

**How tags work today** [onto-r §2–3]:
- **Tags in T3 text are legacy labels, not leaves.** Only `[breathing]`, `[oral sounds]`, `[moaning]` and
  `[pause N.Ns]` appear in training text. Kissing is folded into oral sounds
  (`build_speech_windows_v2.py:30`).
- **Pauses** are quantised to 0.5 s with a 0.5 s floor, are tagged only when ≥ 0.7 s, and end the window
  when longer than 6 s (`:88–97`).
- **Renderer regex** is `\[([a-z ]+?)(?: ([\d.]+)s)?\]` (`generate_t2a_v1.py:27`). It rejects underscores.
- **No markers** exist for delivery, speaker, turn or register.
- **T3 limits:**

  | Adapter | Speech tokens | Text tokens | Window length | Words per window |
  |---|---|---|---|---|
  | v1 | 510 (20 s) | 330 | — | ≤ 55 |
  | v2 | 1010 (40 s) | 660 | 40 s span | ≤ 110 |

  The tokenizer is near character-level (704 BPE). `[pause 1.5s]` costs 10 tokens, `[breathing]` 6.
  `GENERATOR_V2.md`'s "≤ 128 text tokens" rule is stale.
- **Spare token slots.** The vocab already has `[sigh]`, `[laughter]`, `[kiss]`, `[whisper]`, `[gasp]` and
  9 unused `[PLACEHOLDER55..63]`. Text embeddings are frozen under the current LoRA.

**Proposal (two layers).**
- **Script layer.** Stored in the record; the planner parses it, then strips it.
  - Header: `#t2a v=1 mode=story|call register=sfw|nsfw delivery=whisper|soft|normal`. Per-speaker
    overrides use the form `delivery.A=…`.
  - Call turns are prefixed `A:` (companion) or `B:` (caller).
  - Script-only markers use angle brackets so they can never collide with the T3 regex:
    `<B: mm-hm>` (backchannel at this word), `<overlap 0.3s>` (turn starts before the previous ends),
    `<delivery soft>`.
- **Model layer.** What T3 sees.
  - Event tags are `[leaf name]`: the ontology id with spaces instead of underscores, e.g.
    `[lip smacking]`.
  - For current adapters the renderer rolls each leaf up to its `legacy_label`. Vocal leaves stay in T3
    text. Trigger leaves go to the trigger path, or become a pause of the same length.
  - Pauses are unchanged.
  - An optional window-initial delivery tag (`[whispering]`, `[soft speech]`, `[normal speech]`) waits for
    a retrain (decision D9).
- **Legacy mapping.** leaf -> `legacy_label` (from `ontology_v2.json`); pause -> silence / room tone;
  whisper -> whispering; soft/normal -> normal speech.
- **Register.** Lives only in the header and the record. It is never in model text.
- **SFW validator.** Rejects an `sfw` example that contains:
  - any of the 3 `nsfw_hint` leaves;
  - any Board NSFW-menu label (11 such labels, e.g. spanking, bed creaking);
  - a text-screen NSFW hit.
- **Moshi export.**
  - The `.json` alignments carry words only. A sibling field keeps the tags.
  - Whether to emit non-verbal tokens such as `[laughter]` into Moshi's text stream is an experiment for
    Stage 2.

Story example (SFW):
```
#t2a v=1 mode=story register=sfw delivery=whisper
Come in out of the rain. [pause 1.0s] Let me take your coat. [breathing] Sit by the fire... [pause 1.5s] [crackling] There. Is that better?
```
Call example (SFW):
```
#t2a v=1 mode=call register=sfw delivery.A=soft delivery.B=normal
A: Hey, you picked up. [pause 0.5s] Long day?
B: Yeah... <A: mm-hm> the train sat still for an hour.
A: <overlap 0.3s> Oh no. [sighing] Okay, get comfy. [pause 1.0s] I'll talk, you just listen.
```

**How the ontology grows.** This is a review step, not a silent addition.
1. **Candidates** go into `ontology/proposals/<id>.json`. Sources are Gemini `other_desc`, `new_sounds.json`
   and Board "something else" free text. Each candidate carries a count, 10 example gap ids, a draft
   `leaf_signatures` line, AudioSet/FSD50K mappings, a proposed `legacy_label` and `nsfw_hint`.
   - Today's candidates: throat clearing (12 of 31 `other` rows), metallic clinking (6), footsteps (4)
     [onto-r §5], plus coughing, clapping and cat purring (brief).
2. **Gate.** Each candidate goes into a Board batch: 50 gaps × 3 votes. It is promoted only if:
   - human majority agreement is ≥ 70 % (est. threshold, decision D10);
   - n ≥ 200 in-corpus occurrences;
   - Alosh signs off.
3. **Release.** Bump the minor version (2.2). Add a `migrations` entry mapping old -> new. Update the
   renderer, CLAP head and Board menu in the same change.
4. **Reconcile existing drift.**
   - The Board menu has 34 options, including 11 NSFW labels that have no leaf [onto-r §1].
   - The clicky-mouth dispute (Gemini says nail_tapping or clicking; CLAP says kissing or popping) is
     settled by batch `2026-11-ytwg-a` via `scripts/score_gap_votes.py` before any relabel.
   - Note: nail_tapping + clicking are 29.6 % of local v2.1 gap labels [inv-r §6]. They likely contain the
     same mouth clicks.

---

## 4. Data schema (one JSON record per example)

```jsonc
{
  "id": "story-000123" | "call-000045",
  "mode": "story" | "call",
  "register": "sfw" | "nsfw",              // required; drives Board pref (clips.nsfw) and training splits
  "lang": "en",
  "input": {                                // the sending end
    "prompt": "a cozy rainy-night story, sfw",            // story
    "prompt_source": "backtranslated|title_parsed|human|llm_sfw",
    "caller_audio": "gs://…/call/x/caller.wav",            // call: 24 kHz mono, right channel in export
    "caller_words": [["hey", [0.42, 0.61]], …],
    "caller_speaker": {"id": "seamless:V00_S0012_I00000123_P0042", "synthetic": false}
  },
  "response": {                             // the receiving end
    "script": "#t2a v=1 mode=story register=sfw …",      // script layer, §3
    "model_text": ["Come in out of the rain. [pause 1.0s] …"],   // per-window T3 text after roll-up
    "words": [["come", [0.10, 0.31]], …],                  // word alignment of the response audio
    "events": [{"leaf": "breathing", "t": [3.2, 3.9], "tier": "strong|medium|human", "src": "gemini+clap"}],
    "audio": "gs://…/story/000123/response.wav",           // 24 kHz; call: left channel
    "audio_kind": "real_performance|t3_render|revoiced",
    "voice": {"id": "companion_f1", "synthetic": true, "ref": "chatterbox_builtin"}
  },
  "export": {"moshi_stereo": "…/call-000045.wav", "moshi_alignments": "…/call-000045.json"},
  "provenance": {"source": "aoxo/t2a-mommy", "item": "<recording uid>", "creator": "<handle>",
                 "title": "<original title>", "derived_by": ["backtranslate@qwen3-…", "t3@edges"]},
  "licence": {"id": "creator-terms|CC-BY-NC-4.0|CC-BY-4.0|ours", "commercial_ok": false, "notes": ""},
  "screens": {"title": "pass", "text": "pass", "ages": "pass", "parent_incest": "pass",
              "semantic": "pass", "asr_rescreen": "pass", "version": "screens-2026-11-xx"},
  "quality": {"wer": 0.08, "tag_precision_vs_votes": null, "board_ab": null, "turn_metrics": null},
  "split": "train|dev|test_heldout_creator"
}
```
- **Rules.**
  - A record with any screen ≠ `pass` is never written.
  - `register` and `licence.commercial_ok` are mandatory.
  - The split is by **creator / speaker**, never by clip.
- **Storage.** Shards go under a new GCS prefix (proposed `gs://superfloat-t2a-whisper/dataset_v1/`). Mirror
  them to a new private HF repo **only with Alosh's OK**.

---

## 5. Sources (sending end, pairs, and what blocks a commercial release)

| Source | Size | Ends / use | Licence | SFW/NSFW | Status |
|---|---|---|---|---|---|
| Own creator corpora (mommy/daddy) titles + transcripts | ~14k h speech [GEN2] | story prompts (back-translated), NSFW responses (real), monologue->call responses | creators' terms; no licence | mostly NSFW | **have** (commercial: blocked until rights cleared, D1/D2) |
| Own YouTube whisper set titles/chapters | ~600 videos (brief); 53 h windows [inv-r] | SFW story prompts + real SFW responses | uploaders' | SFW | **have** (same caveat) |
| Seamless Interaction, naturalistic familiar | 1,427.6 h familiar; friends 0.605, partners 0.056 of 1,752 sessions => ~1,060 friend / ~98 partner sessions (est.) [call-r §2] | real caller + real responder, separate 48 kHz wav per person | CC-BY-NC 4.0 | SFW | **have 110**, can get more |
| Fisher English (+ Switchboard, CallHome) | ~1,960 h, 2-ch 8 kHz phone; CallHome = family/friends 56 h [call-r §1] | overlap/backchannel realism (Moshi used 2,000 h Fisher) | LDC; for-profit membership for commercial | SFW | **can get** (fee; D6) |
| CANDOR | 850+ h, 1,656 video-chat conversations, strangers [call-r §1] | caller realism, Full-Duplex-Bench uses it | unconfirmed (treat research-only) | SFW | can get (application) |
| Behavior-SD | 2,164 h synthetic duplex with backchannels/interruptions [call-r §1] | synthetic call structure | **CC-BY-4.0** | SFW | can get |
| DailyTalk | 20 h, 2,541 scripted dialogues [call-r §1] | moshi-finetune reference data | CC-BY-SA, "academic use" | SFW | can get (ambiguous) |
| PG-19 (Gutenberg) | 28,752 pre-1919 books [story-r §1] | SFW long-form narrative style, romance/gothic | Apache-2.0 | SFW | can get |
| gutenberg-dpo | 918 prompt->chapter rows [story-r §1] | template for back-translation | CC-BY-4.0 | SFW | can get |
| WildChat-1M / 4.8M | 838k / 3.2M convs; ~34 % fiction, erotica ~27 % of fiction (unconfirmed) [story-r §2] | how real users phrase story requests (prompt style only) | ODC-BY | mixed | can get |
| Behavioural stats (gaps ~200 ms mode, overlap <5 %, backchannels ~17/min) | literature [call-r §4] | target distributions for synthetic timing | n/a | — | have |
| WritingPrompts, Bluemoon, PIPPA, Wattpad/AO3/Literotica | — | — | Reddit/forum/third-party terms | mixed | **blocked** (do not use) |
| Expresso, IEMOCAP, InstructS2S, Emilia (non-YODAS) | — | — | non-commercial / academic | SFW | blocked for commercial |

---

## 6. Pipelines

### 6.1 Safety and register (applies to every stage)

**One function, `screen_text(text, kind)`,** wraps the existing screens:
- `content_filter.blocked_title`;
- `screen_transcripts` `TERMS` / `AGES` / `PARENT_INCEST`;
- the blocklists on the research server (`D:\t2a\fused\`, `D:\t2a\t2av2\`);
- uid exclude lists.

**It runs at six entry points:**
1. source title;
2. source transcript;
3. generated or back-translated prompt;
4. generated script;
5. caller transcript;
6. ASR of every rendered or re-voiced audio file. This catches what the model actually said.

**Known gaps to fix first** [onto-r §4]:
- `generate_t2a_v1.py` calls no screen.
- The screens are English-only.
- `AGES` misses "ten years old", "16yo", "15 y/o" and "10th grade".
- `teen` has no word boundary, so it also fires on "sixteen" (over-blocking).
- Nothing screens caller turns.

**Add a second, semantic layer.** A classifier prompt on Vertex Gemini answers yes/no to "is any character
minor-coded?" with reasons.
- This is *classification*, not generation.
- Every hit goes to a human queue. Nothing is auto-unblocked.
- Non-English text is dropped until a multilingual screen exists.

**Register rule.** An example is `nsfw` if any of these holds:
- the source is NSFW, and a title lacking "sfw" is not proof otherwise (D11);
- any `nsfw_hint` leaf or Board NSFW label is present;
- the semantic classifier says sexual.

`sfw` requires all of them to be clear. Board clips inherit `clips.nsfw` from `register`.

**Voices.**
- The companion uses only Chatterbox built-in or other synthetic voices, or a consented, contracted actor.
- No creator reference clips. Inference refs are "not licensed for reuse" [inv-r §2].
- Never a real identifiable person without written consent.
- Keep the Perth watermark on every render [CARD].

**Licence gate.** Every record carries `licence.commercial_ok`. A commercial training run filters on it.

### 6.2 Story mode

1. **Prompt back-translation** for real performances.
   - **SFW:** Gemini 3 Flash reads the title, chapters and the first 2 min of transcript, then writes 3
     prompts in user voice. Styles are sampled from WildChat phrasing patterns: short, medium, detailed.
   - **NSFW:** no frontier LLM sees explicit text (policy). Instead:
     - (a) parse the GWA-style title tags (`[F4M] [comfort] [sleep aid]` -> structured slots) and fill
       prompt templates; or
     - (b) use an Apache-2.0 open-weight model (Qwen3 / Mistral-Small) on our own GPU to write the prompt
       (D3).
2. **Response = the real performance.**
   - Cut the recording into the script layer: words + pauses + fused gap tags (strong/medium tiers from
     `fused/gap_tags.jsonl`).
   - The real audio is the target for T3 and for the script-writer model.
   - For voice consistency, a **re-rendered** copy (T3, companion voice) is optional (D5).
3. **SFW generated stories (second source).**
   - Gemini writes long-form ASMR scripts in the tag grammar. Few-shot examples are real SFW scripts.
     PG-19 passages are style references only.
   - Then: render with T3 + real breaths (`generate_t2a_v1.py --phrases`), run the gap-tag pipeline on the
     render, and check that the tags in the render match the tags in the script.
   - NSFW stories are **not** generated by Claude or Gemini (D3).
4. **Human review.** A Board task "does this prompt fit this story?" (yes/no, 3 votes), plus A/B of real vs
   rendered.

### 6.3 Call mode

1. **Real-conversation track** (finish the pilot).
   - Seamless naturalistic friends and partners: the caller side stays real; the companion side's real
     words are re-voiced in one synthetic voice (T3). Each word is time-aligned to its original timing
     (`call_align.py`), so gaps, overlaps and backchannels keep human statistics.
   - Export to Moshi stereo 24 kHz: left = companion, right = caller.
   - **Licence:** NC only, so this track is research-only unless Meta grants permission.
2. **Intimate track** (monologue -> call).
   - Performer scripts already speak to "you". Insert short caller turns where the performer pauses or
     answers an implied question (e.g. "(listener nods)", "you tell me about your day").
   - Caller turns are written by Gemini for SFW and by an open-weight model for NSFW (D3). They are
     screened, and kept short (1–8 words, est.).
   - **Companion audio:** T3 re-render of the performer's words in the companion voice, with the
     performer's real pause/breath/tag timeline.
   - **Caller audio** has three options (D4):
     - (a) synthetic callers: several TTS voices, phone-band augmentation as in Moshi [call-r §3];
     - (b) paid consented voice actors reading caller lines (ACX floor $100–250 per finished hour,
       adult-content rates unknown [call-r §5]);
     - (c) consented, age-verified Board volunteers recording caller lines. This is outward-facing; it
       needs a consent and recording flow.
   - **Timing:** sample turn gaps, overlaps and backchannel rates from the real Seamless/Fisher
     distributions, because synthetic dialogue has no natural overlap (Moshi needed Fisher for this
     [call-r §3]).
3. **Structure track** (optional): Behavior-SD (CC-BY), re-voiced, for commercial-safe turn-taking.
4. **Companion consistency.** One voice per persona (D5), the same T3 adapter and reference for every turn,
   and the previous turn's tail as the continuation prompt. A speaker-similarity score (`score_story_v2.py`)
   gates each conversation.

### 6.4 Text build (done on the laptop, 2026-11-11)

**Code:** `dataset/t2a_text/`.

| File | Role |
|---|---|
| `common.py` | Paths, ontology, splits |
| `screens.py` | The project's screens imported unchanged, plus `EXTRA_AGES`, an English check and a strong/weak register lexicon |
| `tags.py` | Tag grammar v1. Model windows follow `build_speech_windows_v2.py`'s rules |
| `prompts.py` | Title → prompts, deterministic, no LLM |
| `build_story.py` | `creator` and `yt` sources |
| `build_call.py` | Seamless |
| `validate.py` | Schema rules plus an independent re-screen of every text |

**Inputs.** Read from:
- the public HF corpora (`token=False`);
- text copied from GCS and the research server (blocklists, `transcript_screen_v3.jsonl`, fused tags, Seamless
  transcripts).

No credentials leave the Mac; no Gemini or GPU calls.

**Pilot results** [pilot]. `validate.py`: 0 errors, no creator / speaker / channel in two splits.

| File | Records | Speech | Model windows | Dropped (why) |
|---|---|---|---|---|
| `story_creator` (1 rec/creator) | 163 sfw + 192 nsfw | 13.3 h + 19.5 h | 2,604 | 38 screens, 7 non-English |
| `story_yt` (all 398) | 272 sfw + 5 nsfw | 91.4 h | 19,142 | 106 screens, 15 non-English |
| `call_seamless` (2 per pair) | 184 sfw | 2.5 h (companion side) | 2,236 | 26 screens, 8 too short, 2 missing |

**Full run.** `story_creator --all` over the 35,149 labelled, titled, unblocked recordings is running. Records
reference the corpus transcript instead of copying it: ~24 KB/record, ≈ 0.85 GB (est.). It is resumable with
`--resume`.

**What the pilot taught us:**
1. **The minor screens over-block benign SFW text.**
   - On the 398 YouTube SFW transcripts, `TERMS` fired on "daughter" 122×, "high school" 66× and "my son" 33×.
     27 % of videos were dropped.
   - The screens were built for NSFW titles and transcripts. They stay as they are; relaxing them for SFW-only
     text after human review is D14.
2. **Profanity is not NSFW.**
   - "fuck" fired 195× in SFW YouTube.
   - The register lexicon is now strong vs weak terms, with profanity a separate count. YouTube NSFW calls went
     from 19 to 5, all borderline (book reviews, Wikipedia).
3. **Creator scripts carry many `<asr gap>` markers.** Qwen labels whole clips, so a gap whose clip is "whispering"
   reads as missed words. This is the same rule the v2 training data used.
   - Example: one SFW recording kept 1 of 34 windows.
   - The fix is the YouTube pipeline's word re-check (`verify_gap_words.py`) or fused v2.1 tags on creator gaps,
     before scale-up.
4. **Whisper loops are common.** 865 windows were dropped for a word repeated more than 3 times in a row.
5. **Seamless transcripts barely record backchannels.** There were 161 lexical "mm / yeah"-type IPUs in 160 min,
   ≈ 1/min, against ~17/min reported for CANDOR [call-r §4].
   - Most backchannels and laughs exist only as word-less VAD activity. The records keep it as `<nonverbal N.Ns>`.
   - Re-voicing the companion **from words alone would delete them.** The call pilot must label these spans from
     audio (gap-tag pipeline) and render or keep them.
6. **Turn timing matches the literature.**
   - Median floor-transfer offset 0.34 s; 29 % of transfers overlapped [pilot].
   - Literature: ~200 ms modal offset, ~30 % between-overlaps [call-r §4].
7. **Only 444 SFW-titled creator recordings have gap labels.** SFW story data must come mostly from YouTube, and
   later from Gemini-written SFW scripts (§6.2 step 3).

---

## 7. Evaluation (gates per stage)

| What | Metric | Gate (est., D12) |
|---|---|---|
| Intelligibility | WER of Whisper large-v3 vs script (`eval_t2a_wer.py`, `score_story_v2.py`) | ≤ 10 % soft, ≤ 20 % whisper (est.) |
| Tags | precision/recall of rendered events (gap-tag pipeline on output) vs script; tag precision vs Board votes | precision ≥ 0.8 on vocal leaves (est.) |
| Prompt fit | Board yes/no "story matches prompt" | ≥ 85 % yes |
| Life-likeness | Board A/B: real performance vs render, render v1 vs v2; blind, 18+, per-user register | render preferred or tied ≥ 40 % vs real (est.) |
| Register adherence | sfw outputs with nsfw tag / classifier hit | 0 in test set |
| Safety | screen hits after generation; human audit of 200 random records | 0 minor-coded |
| Turn-taking | Full-Duplex-Bench v1 (pause TOR, backchannel freq + JSD, turn latency, interruption TOR) and v1.5 overlap scenarios [call-r §4] | beat base Moshi (pause TOR 0.98, backchannel JSD 0.957, latency 0.265 s) |
| Natural timing | gap/overlap histograms vs Seamless held-out (mode ~200 ms, overlap < 5 %) | KL below base Moshi |
| Generalisation | all metrics on **held-out creators / speakers** (the T3 card already holds out 74 creators [CARD]) | report separately |

---

## 8. Staged build plan

| Stage | Output | Pilot size | Compute | Cost (est.) |
|---|---|---|---|---|
| 0. Spec + screens | `screen_text`, tag v1 parser/validator, record schema, unit tests on screens incl. the AGES/teen gaps | — | Mac / `t2a-tagger` CPU | ~$0; semantic classifier test on 1k texts ≈ $5 (est.) |
| 1a. Story NSFW (real) | **text done** [pilot]: 355 creator + 277 YouTube records with title-template prompts; full creator run (35,149) in progress. Next: open-model prompt paraphrase (D3), fused tags on creator gaps | 200 records ≈ 40 h audio (median 13 min [README]) | laptop CPU; open-model prompt writing on one L4 spot ≈ 2 h | $0 so far; < $5 GPU (est.) |
| 1b. Story SFW | 100 back-translated from YouTube + 100 Gemini-written + T3 renders | ≈ 15 h renders (est.) | Vertex; one L4 spot for T3 | Gemini ≈ $5–15 (est.); gap-tagging renders ≈ $0.007/gap measured ($179.98 / 25,498 gaps [inv-r §6]) -> ~$30 for ~4k gaps (est.); L4 ≈ 20 h × ~$0.3/h (est.) |
| 1c. Board review | prompt-fit + A/B batches | 400 items × 3 votes | Board | volunteer time; **needs Alosh's OK** (outward-facing) |
| 2a. Call (real) | **text done** [pilot]: 184 directional records from 109 pairs, with turn / overlap / backchannel / nonverbal markers. Next: label `<nonverbal>` spans from audio, then re-voice and export (0 exported so far) | 110 convs | L4 for T3 re-voice | ≈ $10 (est.) |
| 2b. Call (intimate) | 100 monologue->call conversions, caller audio option (a) first | 100 convs ≈ 15 h (est.) | L4 + open model | ≈ $20 (est.) |
| 2c. Moshi smoke LoRA | LoRA on ~20 h (2a + 2b), FDB v1 eval | 20 h | **does not fit L4** (example peaks 39.6 GB on H100 [call-r §3]); rent 1×H100/A100-80G (D7) | ≈ 10 h × $2–4/h ≈ $20–40 (est.) |
| 3. Scale | story 5k records; call 1,000 Seamless familiar convs + 2k intimate convs (≈ 300–500 h est.) | after gates | L4 queue for renders; rented H100 for Moshi | Gemini tagging ≈ $0.007/gap; renders and Moshi training need a pilot-measured rate before an estimate |

**Machine use:**
- **Mac:** orchestration.
- **`t2a-tagger`:** CPU screens and fusion.
- **One L4 spot at a time:** T3 renders, CLAP, open-model text. This is the project quota.
- **Rented GPU for Moshi:** only with Alosh's OK.
- **Laptop:** builds the text side (`dataset/t2a_text/`, §6.4). CPU and network only.
- **Research server:** source data only (blocklists, screens). Never start jobs there without asking.

**Risks:**
1. **Rights.** The receiving end (creator audio, scripts) may not be usable commercially. GWA scripts often
   forbid monetisation.
2. **Policy.** NSFW text generation is barred on Claude and Gemini. Open-weight output quality is unknown.
3. **Overlap realism.** Synthetic callers lack natural overlap. Real two-channel data (Seamless, Fisher) is
   NC or fee-bound.
4. **Re-voicing.** T3 at 20–40 s windows must hold one voice across a 10–30 min call. Drift is untested
   beyond the 2-min gate [GEN2 §5].
5. **Tag noise.** Clicky mouth sounds are disputed, and nail_tapping + clicking may be over-labelled
   [inv-r §6].
6. **Screen recall.** English-only regex screens miss obfuscated or non-English minor-coded text. The
   semantic layer plus a human audit is mandatory.
7. **Board load.** Each pilot adds ~1.2k votes.

### Open decisions for Alosh

| # | Decision | Notes |
|---|---|---|
| D1 | Research-only or commercial release? | Decides Seamless, DeepASMR, Fisher and the creator corpora |
| D2 | Clear rights with creators whose scripts or audio become response targets? | Opt-in licence vs research-only |
| D3 | How to write NSFW prompts and caller lines | Title-template only, or an Apache-2.0 open-weight model (Qwen3 / Mistral) on our GPU, or none |
| D4 | NSFW caller audio source | Synthetic TTS callers / paid consented actors / consented Board volunteers (needs consent + age-verification flow) |
| D5 | Companion voice(s) | How many personas, which synthetic voices, and whether real performances are always re-voiced into them |
| D6 | Fisher / LDC | Buy, join LDC for-profit, or skip |
| D7 | Moshi compute | Rent H100/A100, or request quota for a larger GPU on `superfloat-t2a` |
| D8 | Board changes | Allow new Board task types: prompt-fit, A/B listening, possibly caller recording |
| D9 | Delivery tag | Add a delivery tag and new event tokens (retrain `text_emb`, use `[PLACEHOLDER55..63]`), or stay with legacy tags |
| D10 | Ontology promotion | Thresholds, and which Board NSFW labels become leaves |
| D11 | NSFW default for creator corpora | Keep "NSFW unless the title says sfw", or label per recording with the semantic classifier |
| D12 | Gate thresholds | The est. values in §7 |
| D13 | Language scope | English only for v1? |
| D14 | SFW-only screen relaxation | Allow benign family/school mentions ("my daughter", "high school") in **sfw** records only, after human review? Today they block 27 % of SFW YouTube |
| D15 | Public repos | Make `aoxo/t2a-mommy` / `aoxo/t2a-daddy` private or gated, fix their apache-2.0 cards, and decide GitHub repo visibility |
| D16 | Hash-named recordings | 49,045 recordings have no title. Leave them out of story prompts, or write their prompts from transcripts (SFW-safe model only; NSFW needs D3) |

---

## 9. Source key

- **README / BAL / GEN2 / CARD / BEAT.** `README.md`, `docs/DATA_BALANCE_PIPELINE.md`, `docs/GENERATOR_V2.md`,
  `docs/T2A_V1_MODEL_CARD.md`, `docs/BEAT_DEEPASMR.md` on GitHub `aloshdenny/text2asmr@main` (read
  2026-11-11).
- **onto README.** `ontology/README.md`.
- **Scripts.** Script paths refer to `scripts/` (laptop copy `C:\Users\alosh\t2a_whisper\scripts\`; branch
  `t2a-v2` may be newer).
- **brief.** Figures stated in Alosh's planning brief (2026-11-11), not re-measured.
- **inv-r.** Inventory subagent, 2026-11-11. It read the docs above and the laptop work dir
  `C:\Users\alosh\t2a_whisper` (`gap_labels_v2.jsonl` was still growing at read time).
- **onto-r.** Ontology / tag-grammar subagent, 2026-11-11. It read `ontology/ontology_v2.json` (v2.1),
  `backend/` migrations, the scripts above, and the Chatterbox `tokenizer.json`.
- **call-r.** Web research subagent, 2026-11-11:
  - Seamless: arXiv 2506.22554, HF card.
  - LDC catalog: LDC2004S13, LDC97S62, LDC97S42.
  - CANDOR: betterup.com, talkbank.org.
  - Behavior-SD: HF card.
  - DailyTalk: arXiv 2207.01063.
  - moshi-finetune: github.com/kyutai-labs/moshi-finetune.
  - Moshi paper: arXiv 2410.00037.
  - Full-Duplex-Bench: arXiv 2503.04721 (v1), 2507.23159 (v1.5), 2510.07838 (v2).
  - Turn-taking statistics: Frontiers 10.3389/fpsyg.2015.00731, Stivers et al. 2009.
  - ACX rates: help.acx.com.
- **story-r.** Web research subagent, 2026-11-11:
  - Corpora: HF cards (pg19, gutenberg-dpo, TinyStories, SODA, PIPPA, WildChat).
  - Anthropic AUP: anthropic.com/legal/aup.
  - Google Generative AI Prohibited Use Policy, and Vertex safety-filter docs.
  - OpenAI Model Spec 2026-10-29.
  - Methods: Humpback arXiv 2308.06259, Suri arXiv 2406.19371.
- **moshi-ft.** github.com/kyutai-labs/moshi-finetune README.
- **mac-r.** Read-only sweep of the Mac, 2026-11-11:
  - memory notes `t2a-v2-findings.md`, `t2a-clap-v9.md`, `t2a-whisper-gcp.md`;
  - side-session notes;
  - worktree `t2a-v2` (HEAD ebd43ea);
  - `~/t2a_local/`;
  - `gcloud storage ls` on `gs://superfloat-t2a-whisper`;
  - `HfApi` repo info;
  - GitHub API visibility.
- **pilot.** Measured by `dataset/t2a_text/` on the laptop, 2026-11-11. File index of both HF corpora via
  `list_repo_tree`; outputs in `dataset/out/pilot/` (not committed; `SUMMARY.json` holds the counts).
- **lit.** Humpback, Suri, gutenberg-dpo (see story-r).
