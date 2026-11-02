#!/usr/bin/env python3
"""Content screen for DeepASMR-DB (Leying/DeepASMR-dataset) before anything from it is stored or trained on.

The same terms as the soundgasm screens (2026-11-01 versions, minor-coded material only), in this order:
  1. title: content_filter.blocked_title on the episode id (the YouTube title, hyphenated) -> the whole episode
  2. co-occurrence: an episode with any minor-coded hit (content_filter.BLOCK, screen_transcripts TERMS / AGES /
     PARENT_INCEST) anywhere AND any sexual term (SEXUAL below) anywhere in its transcript or title -> the whole episode
  3. transcript: a minor-coded hit in an utterance's own text -> that utterance and --neighbours on each side

DeepASMR episodes are hours-long SFW readings (library books, menus, stories) that mention "school", "child" or
"daughter" somewhere in 87% of them, so the transcript screen works per utterance here, not per recording as on
soundgasm: a matching utterance is blocked together with --neighbours utterances on each side of it (a story passage
about a child goes, not just the sentence with the word). --episode-level restores the soundgasm rule (any hit blocks
the whole episode). Every utterance's verdict and its episode's hit count are written, so a stricter cut can be applied
later without rescreening.

  python screen_deepasmr.py --meta DeepASMR_metadata.jsonl --out deepasmr_screen.jsonl [--lang english]
Out rows: {audio, idx, episode, speaker, lang, keep, why, episode_hits}; idx = the utterance's row number in the
metadata, which is also its row number across the parquet shards (741 rows per shard to 420, 740 from 421).
"""
from __future__ import annotations
import argparse, json, re, sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from content_filter import BLOCK, blocked_title
from screen_transcripts import AGES, PARENT_INCEST, TERMS

# Sexual-content terms for the episode co-occurrence rule (2026-11-02, via the parent session): neither content_filter
# nor screen_transcripts has such a list, since the soundgasm corpora are adult by definition. Deliberately broad
# (a false hit only matters in an episode that also has a minor / school / age / incest hit, and then costs that one
# episode). "chicken / turkey / duck breast" is excluded: DeepASMR reads lunch menus aloud.
SEXUAL = re.compile(r"\b(sex|sexy|sexual\w*|orgasm\w*|cum|cumming|moan\w*|arous\w*|horny|naked|nude|nudity|erotic\w*|nsfw|porn\w*"
                    r"|masturbat\w*|penis|cock|pussy|clit\w*|nipples?|boobs?|tits|breasts|(?<!chicken )(?<!turkey )(?<!duck )breast"
                    r"|fuck\w*|kinky|kink|fetish\w*|foreplay|intercourse|climax\w*|lingerie|thrust\w*|spank\w*|bdsm"
                    r"|seduc\w*|strip(ping|per)?|undress\w*|make love|making love|lust\w*|grope\w*|fondl\w*|bondage)\b")


def order(audio: str) -> tuple:
    """Utterance order inside an episode: .../splitted/output_<piece>_<segment>_<n>.wav"""
    m = re.search(r"output_(\d+)_(\d+)_(\d+)\.wav$", audio)
    return tuple(map(int, m.groups())) if m else (1 << 30, 0, 0)


def hits(text: str) -> list[str]:
    t = (text or "").lower()
    h = [m.group(0) for p in (BLOCK, TERMS, AGES) for m in p.finditer(t)]
    if PARENT_INCEST.search(t): h.append("parent+incest")
    return h


def sexual(text: str) -> list[str]:
    return [m.group(0) for m in SEXUAL.finditer((text or "").lower())]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lang", nargs="*", default=["english"])
    ap.add_argument("--neighbours", type=int, default=2)
    ap.add_argument("--episode-level", action="store_true", help="soundgasm rule: any hit blocks the whole episode")
    a = ap.parse_args()
    rows = [dict(json.loads(l), idx=i) for i, l in enumerate(a.meta.open(encoding="utf-8"))]
    eps = defaultdict(list)
    for r in rows:
        if r["language"] in a.lang: eps[(r["speaker_id"], r["episode_id"])].append(r)
    out, why = [], Counter()
    for (spk, ep), rs in eps.items():
        rs.sort(key=lambda r: order(r["audio"]))
        h = [hits(r["transcript"]) for r in rs]
        n_hits = sum(map(bool, h)); title = blocked_title(ep)
        sx = Counter(w for r in rs for w in sexual(r["transcript"]) + sexual(ep.replace("-", " ")))
        cooc = bool(n_hits and sx)               # sexual content anywhere + a minor-coded hit anywhere: the whole episode
        for i, r in enumerate(rs):
            if title: w = "title"
            elif cooc: w = "episode: sexual + minor-coded co-occurrence"
            elif h[i]: w = "transcript: " + ",".join(sorted(set(h[i])))
            elif a.episode_level and n_hits: w = "episode transcript"
            elif any(h[max(0, i - a.neighbours): i + a.neighbours + 1]): w = "next to a transcript hit"
            else: w = ""
            why[w.split(":")[0] or "keep"] += 1
            out.append({"audio": r["audio"], "idx": r["idx"], "episode": ep, "speaker": spk, "lang": r["language"],
                        "keep": not w, "why": w, "episode_hits": n_hits, "episode_sexual_hits": dict(sx)})
    out.sort(key=lambda r: r["idx"])
    a.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    print(f"{len(out)} utterances in {len(eps)} episodes: {dict(why)} -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
