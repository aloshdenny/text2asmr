#!/usr/bin/env python3
"""Self-contained listening page for checking the nonverbal detector on our own creators.

For each class: up to --per-class events from distinct creators (half the most confident, half random above the
threshold, so the yes-rate estimates precision at the threshold). Each clip = event +-1 s, mp3 64 kb/s, embedded.
The page stores answers locally and has a "Copy results" button that gives a short code to paste back in chat.

  python nvdet_listen_page.py --rows vm_listen/vocal_map.0of1.jsonl --out listen.html
"""
from __future__ import annotations
import argparse, base64, html, json, random, subprocess, tempfile
from collections import defaultdict
from pathlib import Path

ORDER = ["laugh", "giggle", "chuckle", "scream", "shout", "crying", "sigh", "gasp", "sneeze", "cough", "breath", "burp", "whisper"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rows", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--per-class", type=int, default=10); ap.add_argument("--thr", type=float, default=0.5)
    a = ap.parse_args(); random.seed(3)
    ev = defaultdict(list)
    for l in open(a.rows):
        d = json.loads(l)
        if d.get("error"): continue
        for e in d.get("events", []):
            if e["peak"] >= a.thr and e["cls"] in ORDER: ev[e["cls"]].append({**e, "repo": d["repo"], "path": d["path"]})
    picks = []
    for c in ORDER:
        xs = ev.get(c, []); seen = set(); chosen = []
        def take(pool, n):
            for e in pool:
                who = e["path"].split("/")[0]
                if len(chosen) >= n: break
                if who in seen: continue
                seen.add(who); chosen.append(e)
        take(sorted(xs, key=lambda e: -e["peak"]), a.per_class // 2)
        rest = xs[:]; random.shuffle(rest); take(rest, a.per_class)
        picks += [(c, e) for e in chosen]
        print(c, len(xs), "events ->", len(chosen))
    from huggingface_hub import hf_hub_download
    tmp = Path(tempfile.mkdtemp()); items = []
    for i, (c, e) in enumerate(picks):
        f = hf_hub_download(e["repo"], e["path"], repo_type="dataset", local_dir=str(tmp))
        st = max(0.0, e["start"] - 1.0); du = min(e["end"] + 1.0 - st, 8.0)
        mp3 = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{st:.2f}", "-t", f"{du:.2f}", "-i", f, "-ac", "1", "-ar", "24000",
                              "-b:a", "64k", "-af", "loudnorm=I=-20:TP=-2", "-f", "mp3", "-"], capture_output=True).stdout
        items.append({"id": f"{c}{i}", "cls": c, "p": e["peak"], "b64": base64.b64encode(mp3).decode()})
        Path(f).unlink(missing_ok=True)
    sections = []
    for c in ORDER:
        rows = [it for it in items if it["cls"] == c]
        if not rows: continue
        cards = "".join(f'''<div class="clip" data-id="{it['id']}"><audio controls preload="none" src="data:audio/mpeg;base64,{it['b64']}"></audio>
<span class="p">{it['p']:.2f}</span><button data-v="y">Yes, {html.escape(c)}</button><button data-v="n">No</button>
<button data-v="o">Some other sound</button></div>''' for it in rows)
        sections.append(f"<h2>{html.escape(c)} <small>({len(rows)} clips)</small></h2>{cards}")
    page = f'''<!DOCTYPE html><html><head><meta charset="utf-8"><title>Detector listening check</title><style>
body{{font:15px -apple-system,Helvetica,sans-serif;max-width:860px;margin:24px auto;padding:0 16px;color:#222}}
h2{{margin:28px 0 8px;text-transform:capitalize}} small{{color:#888;font-weight:normal}}
.clip{{display:flex;gap:8px;align-items:center;padding:6px 0;border-bottom:1px solid #eee}} audio{{height:32px;width:300px}}
.p{{color:#888;width:36px;font-variant-numeric:tabular-nums}} button{{padding:4px 10px;border:1px solid #bbb;background:#fff;border-radius:6px;cursor:pointer}}
button.on[data-v=y]{{background:#d6f5d6;border-color:#4a4}} button.on[data-v=n]{{background:#f8d7d7;border-color:#c44}} button.on[data-v=o]{{background:#fff2c6;border-color:#c90}}
#bar{{position:sticky;top:0;background:#fff;padding:10px 0;border-bottom:2px solid #222;display:flex;gap:12px;align-items:center}}
</style></head><body><div id="bar"><b>Is the detector right?</b><span id="n">0 answered</span><button id="copy">Copy results</button><span id="msg"></span></div>
<p>Each clip is about a second either side of what the detector found. Mark <b>Yes</b> if you hear that sound, <b>No</b> if not,
or <b>Some other sound</b> if there is a different non-speech sound. The grey number is the detector's confidence. When done, press
<b>Copy results</b> and paste the code into the chat.</p>{"".join(sections)}
<script>
const K="nvdet_listen_v1",S=JSON.parse(localStorage.getItem(K)||"{{}}");
function paint(){{document.querySelectorAll(".clip").forEach(d=>d.querySelectorAll("button").forEach(b=>b.classList.toggle("on",S[d.dataset.id]===b.dataset.v)));
document.getElementById("n").textContent=Object.keys(S).length+" answered";}}
document.querySelectorAll(".clip button").forEach(b=>b.onclick=()=>{{S[b.parentElement.dataset.id]=b.dataset.v;localStorage.setItem(K,JSON.stringify(S));paint();}});
document.getElementById("copy").onclick=()=>{{const t="NVDET1:"+Object.entries(S).map(([k,v])=>k+"="+v).join(",");
navigator.clipboard.writeText(t).then(()=>document.getElementById("msg").textContent="Copied — paste it in the chat.",()=>prompt("Copy this:",t));}};
paint();</script></body></html>'''
    Path(a.out).write_text(page); print("wrote", a.out, len(items), "clips")


if __name__ == "__main__": main()
