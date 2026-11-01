#!/usr/bin/env python3
"""Recordings whose titles put minors, school / teen settings, age play or incest in a sexual scene. Nothing from them is
served to labellers or trained on: the fusion (merge_votes.py --exclude), CLAP training (train_clap_v8.py --exclude),
the crowd queue (sync/push_clips.py --exclude; sync clips already queued are blocked with admin_block_clips) all
read the uid list this writes.

Titles are the only screen here: ~49k recordings have hash file names and need their metadata screened separately.
Broad words that are usually innocent in these titles ("brother" on its own, "bro", "family", "student", "young", "son")
are not on the list; "big / little brother" and the sibling and extended-family words are.

  python content_filter.py --corpora aoxo/t2a-mommy aoxo/t2a-daddy --pools D:/t2a/pool* --out D:/t2a/fused/blocked \\
      --transcripts D:/t2a/fused/transcript_screen.jsonl --yt-candidates D:/t2a/yt_dense/yt_candidates.jsonl \\
      --site-blocked site_blocked_uids.txt
Out: <out>_recordings.txt (corpus file paths, "yt:<video id>" for YouTube) and <out>_uids.txt (every pool uid from
those recordings, plus the site's blocked clips)
"""
from __future__ import annotations
import argparse, glob, json, re
from pathlib import Path

BLOCK = re.compile(r"daughter|step[- ]?(dad|mom|mum|daughter|son|sis|bro|father|mother)|teen|school|classroom"
                   r"|(?<![a-z])(ddlg|cgl|mdlb|ddlb|abdl)(?![a-z])|little (one|girl|boy)|age[- ]?play|ageplay|babysit"
                   r"|(?<![a-z])(child|kid|kids|minor|underage|loli)(?![a-z])"
                   # 2026-10-18: titles saying incest outright, and sibling / extended-family roleplay, were getting through
                   r"|incest|mom ?son|(?<![a-z])(sister|sisters|sis|sibling|siblings|cousin|cousins|aunt|auntie|uncle|niece|nephew)(?![a-z])"
                   r"|(little|big|baby|older|younger|step) ?brother"
                   # 2026-10-22: school settings named without "school" ("Omega classmate in heat")
                   r"|classmates?|homeroom|(?<![a-z])prom(?![a-z])")


def blocked_title(path: str) -> bool:
    """True when a recording's file name (its title) names a blocked theme."""
    # titles separate words with hyphens, underscores or dots ("Little-Girl"): read them as spaces, or the multi-word
    # terms ("little girl", "big brother") never match (they did not before 2026-10-18)
    return bool(BLOCK.search(re.sub(r"[-_.]+", " ", path.split("/")[-1].lower())))


def rec_of(uid: str) -> str:
    return "yt:" + uid.split(":")[1] if uid.startswith("yt:") else re.sub(r"_\d+$", "", uid)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpora", nargs="+", default=["aoxo/t2a-mommy", "aoxo/t2a-daddy"])
    ap.add_argument("--pools", type=Path, nargs="*", default=[])
    ap.add_argument("--transcripts", type=Path, nargs="*", default=[], help="screen_transcripts.py results: their blocked recordings join the list")
    ap.add_argument("--yt-candidates", type=Path, nargs="*", default=[],
                    help="YouTube metadata (do_yt_verified.py candidates): videos whose title or a chapter title is blocked")
    ap.add_argument("--site-blocked", type=Path, nargs="*", default=[],
                    help="uids of clips the site blocked: the clips and their whole recordings join the list")
    ap.add_argument("--out", type=Path, required=True, help="prefix for <out>_recordings.txt and <out>_uids.txt")
    a = ap.parse_args()
    from huggingface_hub import HfApi
    recs = sorted({f for repo in a.corpora for f in HfApi().list_repo_files(repo, repo_type="dataset")
                   if f.endswith((".m4a", ".mp3")) and blocked_title(f)})
    for f in a.transcripts:
        recs = sorted(set(recs) | {r["rec"] for r in map(json.loads, open(f, encoding="utf-8")) if r.get("blocked")})
    for f in a.yt_candidates:      # the corpus title screen never saw YouTube windows (their uids carry only a video id)
        for r in map(json.loads, open(f, encoding="utf-8")):
            titles = [r.get("title") or ""] + [c.get("title") or "" for c in r.get("chapters") or [] if isinstance(c, dict)]
            if any(blocked_title(t.replace("/", " ")) for t in titles): recs.append("yt:" + r["id"])
    site = {u.strip() for f in a.site_blocked for u in open(f, encoding="utf-8") if u.strip()}
    recs = sorted(set(recs) | {rec_of(u) for u in site})
    blocked = set(recs)
    uids = set(site)
    for d in a.pools:
        p = d / "pool.jsonl"
        if p.exists():
            uids |= {u for u in (json.loads(l)["uid"] for l in open(p, encoding="utf-8")) if rec_of(u) in blocked}
    Path(f"{a.out}_recordings.txt").write_text("".join(r + "\n" for r in recs), encoding="utf-8")
    Path(f"{a.out}_uids.txt").write_text("".join(u + "\n" for u in sorted(uids)), encoding="utf-8")
    print(f"{len(recs)} blocked recordings; {len(uids)} pool windows from them -> {a.out}_uids.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
