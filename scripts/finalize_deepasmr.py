#!/usr/bin/env python3
"""T2A v9-base data, second step: ingest_deepasmr.py's measurements -> delivery tags, the speech manifest of
aoxo/t2a-base-ds and T3 training rows with inline pause tags.

Delivery (one ontology_v2 vocal leaf per window, from two cheap acoustic measures):
  whispering     voiced_frac < --whisper-max (aperiodic speech; the autocorrelation voicing of ingest_deepasmr.py, which
                 tracks voicing.py's pYIN at r = 0.74 on 300 utterances)
  normal_speech  voiced, and voice_db >= the speaker's median voiced voice_db + --normal-above-db (projected for this
                 channel's mic gain)
  soft_speech    the other voiced windows
0.45 splits DeepASMR's own titles: "Whisper" episodes have median voiced_frac 0.28, "Soft Spoken" ones p10 0.56.
Absolute level does not separate soft from normal here ("Soft Spoken" episodes are louder than the rest: gain differs
by channel), so loudness is taken relative to each speaker. Agreement with the titles goes into summary.json.

T3 rows ("pack"): consecutive kept utterances of one episode packed to a target length drawn from [--min-s, --max-s]
(<= 20 s, T2A v1's window). DeepASMR ships utterances cut tight (median lead / tail silence 0 s) and without their
timings, and about half of them end within 15 dB of the voice level in their last 60 ms: the cutter took the word's
decay. So the pauses between packed utterances are made, not found:
  * after a clean end (last 60 ms <= --clean-end-db) that finishes a sentence, a share (--pause-p) gets a tagged pause
    of 1-3 s, written into the text as [pause Ns] (T2A v1's tag format) and into the speech as that many tokens of
    near-silence (silence_tokens.pt); other clean ends get an untagged 0.15-0.45 s gap; cut ends are joined directly
  * a pack ends only on a clean end, followed by 0.3 s of quiet before the stop token, so no target teaches the model
    to stop on a clipped word (T2A v2's short lines lost their last words); it starts with 0.12 s of quiet
A pause inside an utterance (>= 0.7 s) is tagged at the punctuation mark nearest its share of the speech time; if no
mark is close, the utterance is left out of the packs (an untagged long pause would teach the model to invent pauses).
The continuation prompt is the last 96 tokens of the utterance(s) just before the pack (else another utterance of the
same episode). [breathing] and other event tags are not written: DeepASMR has no event labels. The soundgasm fine-tune
(v9) teaches them.

  python finalize_deepasmr.py --ingest /workspace/v9 --out /workspace/v9/final
"""
from __future__ import annotations
import argparse, glob, json, random, re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

TOK_S = 0.04
PROMPT_TOKENS = 96
LEAD_S, TAIL_S = 0.12, 0.3                    # quiet before the first word / after the last, before the stop token
PAUSES = [1.0, 1.0, 1.5, 1.5, 2.0, 2.5, 3.0]   # tagged pause lengths inserted between sentences (s)
LICENCE = ("CC BY-NC 4.0 (Leying/DeepASMR-dataset annotations and release); source media from public videos, rights "
           "remain with the original creators")
LEGACY = {"whispering": "whispering", "soft_speech": "normal speech", "normal_speech": "normal speech"}
PUNCT = re.compile(r"[,.!?;:…—-](?=\s)")


def pause_tag(g: float) -> str: return f"[pause {max(0.5, round(g * 2) / 2):.1f}s]"


def order(r):
    m = re.search(r"output_(\d+)_(\d+)_(\d+)\.wav$", r["src_path"])
    return tuple(map(int, m.groups())) if m else (1 << 30, 0, 0)


def tag_internal(text: str, gaps: list, min_gap: float) -> str | None:
    """Insert [pause] tags for internal gaps >= min_gap at the punctuation mark nearest the gap's share of the speech
    time; None when one cannot be placed."""
    gaps = [g for g in gaps if g[1] - g[0] >= min_gap]
    if not gaps: return text
    marks = [m.end() for m in PUNCT.finditer(text)]
    nch = [len(re.sub(r"\s", "", text[:i])) for i in marks]
    total = len(re.sub(r"\s", "", text)) or 1
    used, ins = set(), []
    for s, e, frac in gaps:
        if not marks: return None
        j = min(range(len(marks)), key=lambda k: abs(nch[k] - frac * total))
        if j in used or abs(nch[j] - frac * total) > max(8, 0.12 * total): return None
        used.add(j); ins.append((marks[j], pause_tag(e - s)))
    for pos, tg in sorted(ins, reverse=True): text = text[:pos] + " " + tg + text[pos:]
    return re.sub(r"\s+", " ", text).strip()


def delivery(r, whisper_max, normal_from_db):
    if r["voiced_frac"] < whisper_max: return "whispering"
    return "normal_speech" if r["voice_db"] >= normal_from_db else "soft_speech"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ingest", type=Path, required=True)
    ap.add_argument("--screen", type=Path, required=True, help="screen_deepasmr.py output: only its kept utterances go on "
                    "(the ingest may have read a broader screen); its per-episode counts go into screen_episodes.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--whisper-max", type=float, default=0.45)
    ap.add_argument("--normal-above-db", type=float, default=6.0)
    ap.add_argument("--min-s", type=float, default=2.0)
    ap.add_argument("--max-s", type=float, default=20.0)
    ap.add_argument("--min-gap", type=float, default=0.7)
    ap.add_argument("--clean-end-db", type=float, default=-15.0, help="a pack ends only on an utterance whose last 60 ms is this far under its voice level")
    ap.add_argument("--pause-p", type=float, default=0.4, help="share of clean sentence ends that get a tagged pause")
    ap.add_argument("--min-vnr", type=float, default=25.0, help="utterances noisier than this stay in the manifest but not in T3 rows")
    ap.add_argument("--eval-speakers", default="dust_and_grace_asmr,frivolousfox_asmr")
    ap.add_argument("--shard-rows", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    keep, eps_scr = set(), {}
    for l in open(a.screen, encoding="utf-8"):
        r = json.loads(l)
        if r["keep"]: keep.add(r["idx"])
        e = eps_scr.setdefault(r["episode"], {"episode": r["episode"], "speaker": r["speaker"], "utterances": 0, "kept": 0,
                                              "minor_coded_hit_utterances": r["episode_hits"],
                                              "sexual_terms": r["episode_sexual_hits"], "removed_by": Counter()})
        e["utterances"] += 1; e["kept"] += r["keep"]
        if not r["keep"]: e["removed_by"][r["why"].split(":")[0]] += 1
    with open(a.out / "screen_episodes.jsonl", "w", encoding="utf-8") as fh:
        for e in eps_scr.values(): fh.write(json.dumps({**e, "removed_by": dict(e["removed_by"])}, ensure_ascii=False) + "\n")
    rules = Counter(); [rules.update(e["removed_by"]) for e in eps_scr.values()]
    screen_sum = {"utterances": sum(e["utterances"] for e in eps_scr.values()), "kept": len(keep), "removed_by_rule": dict(rules),
                  "episodes": len(eps_scr), "episodes_removed_whole": {
                      "title": sum(e["removed_by"].get("title", 0) == e["utterances"] for e in eps_scr.values()),
                      "sexual + minor-coded co-occurrence": sum(e["removed_by"].get("episode", 0) == e["utterances"] for e in eps_scr.values())}}
    print(json.dumps(screen_sum))
    U = {}
    for l in open(a.ingest / "utterances.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if r["idx"] in keep: U[r["uid"]] = r
    print(f"{len(U)} utterances, {sum(r['dur'] for r in U.values()) / 3600:.1f} h")

    # ---- delivery: thresholds checked against episode titles ----
    title_cls = lambda ep: ("whisper" if re.search(r"whisper", ep, re.I) and not re.search(r"soft|spoken|no.?whisper", ep, re.I)
                            else "soft" if re.search(r"soft.?spoken", ep, re.I) and not re.search(r"whisper", ep, re.I) else None)
    agree = defaultdict(Counter)
    med = defaultdict(list)
    for r in U.values():
        if r["voiced_frac"] >= a.whisper_max: med[r["speaker"]].append(r["voice_db"])
    normal_from = {k: float(np.median(v)) + a.normal_above_db for k, v in med.items()}
    for r in U.values():
        r["delivery"] = delivery(r, a.whisper_max, normal_from.get(r["speaker"], 99.0))
        t = title_cls(r["episode"])
        if t: agree[t][r["delivery"]] += 1
    dsum = {"method": f"whispering if voiced_frac < {a.whisper_max} (normalised-autocorrelation voicing, 70-400 Hz, "
                      f"speech frames within 30 dB of the p95 level); else normal_speech if voice_db (p95 20 ms frame level) "
                      f">= the speaker's median voiced voice_db + {a.normal_above_db} dB; else soft_speech",
            "normal_from_db": {k: round(v, 1) for k, v in normal_from.items()},
            "counts_h": {k: round(sum(r["dur"] for r in U.values() if r["delivery"] == k) / 3600, 1) for k in LEGACY},
            "by_title": {k: dict(v) for k, v in agree.items()}}
    print(json.dumps(dsum, indent=1))

    # ---- manifest ----
    with open(a.out / "manifest.jsonl", "w", encoding="utf-8") as fh:
        for r in sorted(U.values(), key=lambda r: r["idx"]):
            fh.write(json.dumps({
                "path": r["path"], "source": "Leying/DeepASMR-dataset", "source_id": r["src_path"], "speaker": r["speaker"], "lang": r["lang"],
                "text": r["text"], "ontology_ids": [r["delivery"]], "legacy_labels": [LEGACY[r["delivery"]]], "licence": LICENCE,
                "uid": r["uid"], "episode": r["episode"], "src_path": r["src_path"], "dur": r["dur"],
                "voiced_frac": r["voiced_frac"], "voice_db": r["voice_db"], "vnr_db": r["vnr_db"],
                "pauses": [[g[0], g[1]] for g in r["gaps"] if g[1] - g[0] >= a.min_gap],
                "split": "eval" if r["speaker"] in a.eval_speakers.split(",") else "train"}, ensure_ascii=False) + "\n")

    # ---- T3 rows ----
    tok = {}
    sil_tok = torch.load(a.ingest / "silence_tokens.pt").long()
    sil_tok = sil_tok[len(sil_tok) // 4: 3 * len(sil_tok) // 4]                 # steady-state quiet, away from the edges
    silence = lambda s_: sil_tok.repeat(int(s_ / TOK_S) // len(sil_tok) + 1)[: int(round(s_ / TOK_S))]
    for f in sorted(glob.glob(str(a.ingest / "tok" / "*.pt"))):
        for x in torch.load(f, weights_only=False): tok[x["uid"]] = x
    eps = defaultdict(list)
    for r in U.values(): eps[(r["speaker"], r["episode"])].append(r)
    why = Counter(); rows = []; packs_f = open(a.out / "packs.jsonl", "w", encoding="utf-8")
    for (spk, ep), rs in eps.items():
        rs.sort(key=order)
        for i, r in enumerate(rs):                       # contiguous = no screened-out / dropped utterance in between
            r["_contig"] = i > 0 and (order(rs[i - 1])[0], order(rs[i - 1])[1] + 1) == order(r)[:2]
            r["_text"] = tag_internal(r["text"].strip(), r["gaps"], a.min_gap)
            if r["_text"] is None: why["internal pause not placeable"] += 1
            elif r["vnr_db"] < a.min_vnr: why["noisy"] += 1
        usable = {r["uid"] for r in rs if r["_text"] is not None and r["vnr_db"] >= a.min_vnr and r["uid"] in tok}
        clean = lambda x: x.get("end_rel_db", 0.0) <= a.clean_end_db
        i = 0
        while i < len(rs):
            r = rs[i]
            if r["uid"] not in usable: i += 1; continue
            target, first = rng.uniform(a.min_s, a.max_s), i
            # junction silences are decided first, so the length check counts them
            pack, sil = [r], []
            j = i + 1
            while j < len(rs) and rs[j]["uid"] in usable and rs[j]["_contig"]:
                prev, nxt = pack[-1], rs[j]
                if clean(prev) and re.search(r"[.!?\u2026]['\"]?$", prev["_text"]) and rng.random() < a.pause_p:
                    g = rng.choice(PAUSES)                                   # tagged pause after a finished sentence
                elif clean(prev): g = round(rng.uniform(0.15, 0.45), 2)      # short untagged breath-length gap
                else: g = 0.0                                                # the cutter split running speech: join
                d = sum(x["tokens"] for x in pack + [nxt]) * TOK_S + sum(sil) + g + LEAD_S + TAIL_S
                if d > min(target, a.max_s): break
                pack.append(nxt); sil.append(g); j += 1
            while pack and not clean(pack[-1]):                              # end only on a finished word
                pack.pop(); sil = sil[: len(pack) - 1]
            if not pack: why["no clean end"] += 1; i += 1; continue
            i = first + len(pack)
            parts, text = [silence(LEAD_S)], []
            for k, x in enumerate(pack):
                if k:
                    parts.append(silence(sil[k - 1]))
                    if sil[k - 1] >= a.min_gap: text.append(pause_tag(sil[k - 1]))
                parts.append(tok[x["uid"]]["speech"].long())
                text.append(x["_text"])
            parts.append(silence(TAIL_S))
            speech = torch.cat(parts)
            dur = len(speech) * TOK_S
            if dur < 1.0 or dur > a.max_s + 0.5: why["pack length"] += 1; continue
            # prompt: utterances right before the pack, else any other of the episode
            pr = []
            for x in reversed(rs[max(0, first - 3): first]):
                if x["uid"] in tok: pr.insert(0, tok[x["uid"]]["speech"].long())
                if sum(map(len, pr)) >= PROMPT_TOKENS: break
            if sum(map(len, pr)) < PROMPT_TOKENS:
                others = [x for x in rs if x["uid"] not in {p["uid"] for p in pack} and x["uid"] in tok and len(tok[x["uid"]]["speech"]) >= PROMPT_TOKENS]
                if not others: why["no prompt"] += 1; continue
                pr = [tok[rng.choice(others)["uid"]]["speech"].long()]; why["prompt from elsewhere in episode"] += 1
            prompt = torch.cat(pr)[-PROMPT_TOKENS:]
            w = np.array([x["dur"] for x in pack]); e = np.stack([tok[x["uid"]]["spk"].float().numpy() for x in pack])
            spk_e = (w[:, None] * e).sum(0); spk_e /= np.linalg.norm(spk_e) + 1e-9
            uid = pack[0]["uid"] + (f"_x{len(pack)}" if len(pack) > 1 else "")
            txt = " ".join(text)
            rows.append({"kind": "pack", "uid": uid, "creator": spk, "repo": "Leying/DeepASMR-dataset", "dur": round(dur, 2),
                         "n_windows": len(pack), "text": txt, "speech": speech.to(torch.int16), "prompt": prompt.to(torch.int16),
                         "spk": torch.from_numpy(spk_e).half(), "delivery": Counter(x["delivery"] for x in pack).most_common(1)[0][0]})
            packs_f.write(json.dumps({"uid": uid, "members": [x["uid"] for x in pack], "text": txt, "dur": round(dur, 2),
                                      "speaker": spk}, ensure_ascii=False) + "\n")
            why["packs"] += 1; why["pack tags"] += txt.count("[pause")
    packs_f.close()
    rng.shuffle(rows)
    (a.out / "t3").mkdir(exist_ok=True)
    for k in range(0, len(rows), a.shard_rows):
        torch.save(rows[k:k + a.shard_rows], a.out / "t3" / f"shard_{k // a.shard_rows:05d}.pt")
    durs = np.array([r["dur"] for r in rows])
    summ = {"screen": screen_sum, "utterances": len(U), "hours": round(sum(r["dur"] for r in U.values()) / 3600, 1), "delivery": dsum,
            "t3": {"rows": len(rows), "hours": round(durs.sum() / 3600, 1), "dur_p10_p50_p90": [round(float(np.percentile(durs, q)), 1) for q in (10, 50, 90)],
                   "rows_with_pause_tags": sum("[pause" in r["text"] for r in rows), **why},
            "eval_speakers": a.eval_speakers.split(",")}
    (a.out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ["t3"], indent=1))
    print("FINALIZE_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
