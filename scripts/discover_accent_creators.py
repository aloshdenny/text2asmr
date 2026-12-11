#!/usr/bin/env python3
"""Find ASMR voice creators who speak other languages or English with an accent, for consent outreach. Network-only.

Two sources:
  * soundgasm (the voice corpora's source) via the ilovesoundgasm search API: accent / language words in titles and tags
  * YouTube via yt-dlp search: ASMR searches written in each language, plus English searches for accented ASMR
A creator counts for a language / accent only when at least --min-hits of their posts match it (one tagged post is a
one-off, not their voice). Creators with any minor-coded title (teen, high school, age play, parent-child incest) are
dropped. Creators already in aoxo/t2a-mommy / t2a-daddy are flagged (their training-data consent is on file).

  python discover_accent_creators.py --out-dir ~/t2a_local/accent_creators --existing existing_creators.txt
Writes candidates.jsonl (everything) and creators_for_consent.csv (ranked, one row per creator)."""
from __future__ import annotations
import argparse, csv, json, re, subprocess, time, urllib.parse, urllib.request
from collections import Counter, defaultdict
from pathlib import Path

# soundgasm: accent / language words as creators tag them; key = what we would call the voice
SG = {
    "Spanish / Latin American": ["latina", "spanish accent", "spanish", "español", "espanol", "mexican", "colombian", "argentinian", "puerto rican", "dominican", "cuban", "venezuelan", "chilean", "peruvian"],
    "Portuguese / Brazilian": ["brazilian", "brazilian accent", "portuguese", "português", "brasileira"],
    "French": ["french accent", "french", "français", "francais", "québécois", "quebec"],
    "German": ["german accent", "german", "deutsch"],
    "Italian": ["italian accent", "italian", "italiano"],
    "Russian / Eastern European": ["russian accent", "russian", "ukrainian", "polish accent", "polish", "czech", "slavic"],
    "Nordic / Dutch": ["swedish", "norwegian", "danish", "finnish", "dutch", "nederlands"],
    "Japanese": ["japanese accent", "japanese", "日本語"],
    "Korean": ["korean accent", "korean"],
    "Chinese": ["chinese accent", "mandarin", "cantonese"],
    "South / Southeast Asian": ["indian accent", "indian", "desi", "hindi", "filipina", "filipino", "tagalog", "vietnamese", "thai"],
    "Middle Eastern / Turkish": ["arabic", "arab accent", "persian", "turkish", "greek"],
    "African / Caribbean": ["african accent", "nigerian", "south african", "jamaican", "caribbean"],
    "British Isles": ["british accent", "british", "english accent", "scottish", "irish accent", "irish", "welsh", "northern accent", "cockney"],
    "Australian / NZ": ["australian", "aussie", "new zealand", "kiwi accent"],
    "US regional": ["southern accent", "southern belle", "texan", "new york accent", "boston accent"],
    "_generic accent": ["accent", "foreign accent", "bilingual", "non native"],
}
# YouTube: searches written in the language itself (whisper / roleplay / soft-spoken), plus accented-English searches
YT = {
    "Spanish / Latin American": ["ASMR español susurros", "ASMR en español roleplay", "ASMR latina susurros para dormir", "ASMR mexicana susurros", "ASMR argentina susurros", "ASMR colombiana", "ASMR Spanish accent English", "ASMR Latina accent whisper"],
    "Portuguese / Brazilian": ["ASMR português sussurros", "ASMR brasileira roleplay", "ASMR sussurrando para dormir"],
    "French": ["ASMR français chuchotement", "ASMR roleplay français", "ASMR French accent English whisper"],
    "German": ["ASMR deutsch flüstern", "ASMR deutsch roleplay", "ASMR German accent English"],
    "Italian": ["ASMR italiano sussurri", "ASMR italiano roleplay", "ASMR Italian accent English"],
    "Russian / Eastern European": ["АСМР шепот", "АСМР ролевая игра", "ASMR polski szept", "ASMR Russian accent English"],
    "Nordic / Dutch": ["ASMR nederlands fluisteren", "ASMR svenska viska", "ASMR suomi kuiskaus"],
    "Japanese": ["ASMR 囁き 日本語", "ASMR ロールプレイ 囁き", "ASMR Japanese accent English"],
    "Korean": ["ASMR 한국어 속삭임", "ASMR 롤플레이 속삭임", "ASMR Korean accent English"],
    "Chinese": ["ASMR 中文 耳语", "ASMR 哄睡 耳语"],
    "South / Southeast Asian": ["ASMR hindi whisper", "ASMR Indian accent whisper", "ASMR Tagalog whisper", "ASMR tiếng Việt thì thầm", "ASMR ภาษาไทย กระซิบ"],
    "Middle Eastern / Turkish": ["ASMR عربي همس", "ASMR türkçe fısıltı", "ASMR فارسی"],
    "African / Caribbean": ["ASMR Nigerian accent", "ASMR South African accent", "ASMR Jamaican accent"],
    "British Isles": ["ASMR British accent roleplay whisper", "ASMR Scottish accent", "ASMR Irish accent whisper"],
    "Australian / NZ": ["ASMR Australian accent whisper", "ASMR New Zealand accent"],
    "US regional": ["ASMR southern accent roleplay"],
}
# minor-coded only (feedback rule 2026-11-09); adult student/teacher and adult family roleplay are fine
MINOR = re.compile(r"\b(teen|teenager|underage|high ?school|middle ?school|schoolgirl|school girl|age ?play|ageplay|loli|shota|"
                   r"little sis(ter)?|step ?sis(ter)? and|daughter|son and (mom|dad)|(mom|dad|father|mother) and (son|daughter)|"
                   r"[1-9] years? old|1[0-7] ?y/?o)\b", re.I)
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


PROXY: list[str] = []


def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def sg_search(q, pages):
    cursor = None
    for _ in range(pages):
        url = "https://ilovesoundgasm.com/api/search?" + urllib.parse.urlencode({"q": q, **({"cursor": cursor} if cursor else {})})
        d = None
        for i in range(4):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60) as r: d = json.load(r); break
            except Exception:
                time.sleep(5 * (i + 1))
        if d is None: return
        yield from d.get("items", [])
        cursor = d.get("nextCursor")
        if not d.get("hasMore") or not cursor: return
        time.sleep(0.6)


def yt_search(q, n):
    r = subprocess.run(["yt-dlp", *PROXY, "--flat-playlist", "-J", "--no-warnings", f"ytsearch{n}:{q}"], capture_output=True, text=True, timeout=300)
    try: return json.loads(r.stdout).get("entries") or []
    except Exception: return []


def yt_channel(url):
    r = subprocess.run(["yt-dlp", *PROXY, "--flat-playlist", "-J", "--no-warnings", "--playlist-end", "30", url.rstrip("/") + "/videos"],
                       capture_output=True, text=True, timeout=300)
    try: return json.loads(r.stdout)
    except Exception: return {}


def word_re(w): return re.compile(r"(?<![\w])" + re.escape(w) + r"(?![\w])", re.I)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out-dir", type=Path, required=True); ap.add_argument("--existing", type=Path, required=True)
    ap.add_argument("--sg-pages", type=int, default=6); ap.add_argument("--yt-n", type=int, default=40); ap.add_argument("--min-hits", type=int, default=2)
    ap.add_argument("--yt-channels", type=int, default=200, help="channel pages fetched for subscriber counts and contact emails")
    ap.add_argument("--queries", type=Path, help='json {"SG": {group: [words]}, "YT": {group: [searches]}} replacing the built-in accent queries')
    ap.add_argument("--proxy", help="yt-dlp proxy, e.g. socks5://127.0.0.1:1080")
    a = ap.parse_args(); a.out_dir.mkdir(parents=True, exist_ok=True)
    global SG, YT
    if a.queries: qd = json.load(open(a.queries)); SG, YT = qd.get("SG", {}), qd.get("YT", {})
    if a.proxy: PROXY[:] = ["--proxy", a.proxy]
    existing = {l.strip().lower() for l in open(a.existing) if l.strip()}
    posts = defaultdict(dict)      # (source, creator) -> post id -> post
    cache = a.out_dir / "search_posts.json"   # searches take an hour: a crash after them must not lose them
    if cache.exists():
        for k, v in json.load(open(cache)).items(): posts[tuple(k.split("\t", 1))] = v
        log(f"loaded {len(posts)} creators' posts from {cache.name}; skipping searches")
    for group, words in (SG.items() if not cache.exists() else []):
        for w in words:
            n = 0
            for it in sg_search(w, a.sg_pages):
                if it.get("uploader"): posts[("soundgasm", it["uploader"])][it["id"]] = {**it, "_q": group, "_w": w}; n += 1
            log(f"soundgasm {group:28s} {w!r:22s} +{n}")
    for group, qs in (YT.items() if not cache.exists() else []):
        for q in qs:
            es = yt_search(q, a.yt_n)
            for e in es:
                ch = e.get("channel") or e.get("uploader")
                if ch: posts[("youtube", ch)][e.get("id")] = {"title": e.get("title") or "", "duration": e.get("duration") or 0, "url": e.get("url"),
                                                          "channel_url": e.get("channel_url"), "views": e.get("view_count"), "_q": group, "_w": q}
            log(f"youtube   {group:28s} {q!r:40s} +{len(es)}")
    if not cache.exists(): json.dump({f"{s}\t{w}": v for (s, w), v in posts.items()}, open(cache, "w"), ensure_ascii=False)
    rows = []
    for (src, who), ps in posts.items():
        titles = [p.get("title", "") + " " + " ".join(p.get("tags") or []) for p in ps.values()]
        if any(MINOR.search(t) for t in titles): continue
        votes = Counter()
        for p in ps.values():
            if src == "youtube": votes[p["_q"]] += 1                  # the search language is the evidence
            else:
                text = p.get("title", "") + " " + " ".join(p.get("tags") or [])
                for group, words in SG.items():
                    if any(word_re(w).search(text) for w in words): votes[group] += 1
        real = [(g, n) for g, n in votes.most_common() if not g.startswith("_")]
        if not real or real[0][1] < a.min_hits: continue
        group, hits = real[0]
        p0 = next(iter(ps.values()))
        rows.append({"source": src, "creator": who, "voice": group, "matching_posts": hits, "posts_seen": len(ps),
                     "minutes_seen": round(sum((p.get("duration") or 0) for p in ps.values()) / 60, 1),
                     "in_corpus": src == "soundgasm" and who.lower() in existing,
                     "url": (f"https://soundgasm.net/u/{who}" if src == "soundgasm" else p0.get("channel_url")),
                     "contact_hint": (f"reddit u/{who} (soundgasm names usually match)" if src == "soundgasm" else ""),
                     "sample_titles": [t[:90] for t in titles[:3]]})
    # YouTube channel pages: subscribers, total uploads seen, an email from the description if the creator lists one
    yt = sorted([r for r in rows if r["source"] == "youtube"], key=lambda r: (-r["matching_posts"], -r["minutes_seen"]))[: a.yt_channels]
    for i, r in enumerate(yt):
        if not r["url"]: continue
        d = yt_channel(r["url"]) or {}
        r["subscribers"] = d.get("channel_follower_count")
        em = EMAIL.findall(d.get("description") or "")
        r["contact_hint"] = ", ".join(sorted(set(em))) or "YouTube About page (business email behind captcha)"
        if any(MINOR.search(e.get("title") or "") for e in d.get("entries") or []): r["minor_flag"] = True
        if i % 20 == 0: log(f"channel pages {i}/{len(yt)}")
    rows = [r for r in rows if not r.get("minor_flag")]
    rows.sort(key=lambda r: (r["voice"], r["in_corpus"], -r["matching_posts"], -(r.get("subscribers") or 0), -r["minutes_seen"]))
    with open(a.out_dir / "candidates.jsonl", "w") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    cols = ["voice", "source", "creator", "url", "matching_posts", "posts_seen", "minutes_seen", "subscribers", "in_corpus", "contact_hint", "sample_titles"]
    with open(a.out_dir / "creators_for_consent.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader()
        for r in rows: w.writerow({**r, "sample_titles": " | ".join(r["sample_titles"])})
    c = Counter((r["voice"], r["source"]) for r in rows)
    log(f"{len(rows)} creators; " + "; ".join(f"{v} {s}: {n}" for (v, s), n in sorted(c.items())))


if __name__ == "__main__": main()
