"""Score a detector checkpoint on the human listening-check clips (labels.jsonl + clips/*.mp3).
Per class: how often the checkpoint still fires (>= thr) on clips the listener said yes / no to.
Eval only - these clips come from held-out corpus recordings."""
import argparse, json, os, sys, collections
from pathlib import Path
import numpy as np, librosa, torch
sys.path.insert(0, str(Path(__file__).parent)); from nvdet_train import Det
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--labels", required=True); ap.add_argument("--thr", type=float, default=0.5)
a = ap.parse_args(); base = Path(a.labels).parent
ck = torch.load(a.ckpt, map_location="cpu"); C = ck["classes"]
m = Det(os.path.expanduser("~/panns_data/Cnn14_DecisionLevelMax.pth")); m.load_state_dict(ck["head"]); dev = "cuda" if torch.cuda.is_available() else "cpu"; m.to(dev).eval()
rows = [json.loads(l) for l in open(a.labels) if '"answer": null' not in l]
out = collections.defaultdict(lambda: {"y": [], "n": [], "o": []}); moan = []
for r in rows:
    y, _ = librosa.load(base / r["file"], sr=32000, mono=True)
    with torch.no_grad():
        lg, _ = m(torch.from_numpy(y)[None].to(dev)); p = torch.sigmoid(lg.float()).amax(1)[0].cpu().numpy()
    if r["cls"] in C: out[r["cls"]][r["answer"]].append(float(p[C.index(r["cls"])]))
    if r["cls"] == "crying" and "moan" in C: moan.append(float(p[C.index("moan")]))
res = {}
for c, d in out.items():
    f = lambda xs: f"{sum(x >= a.thr for x in xs)}/{len(xs)}"
    res[c] = {"fires_on_yes": f(d["y"]), "fires_on_no": f(d["n"] + d["o"])}
    print(f"{c:8s} fires on listener-yes {f(d['y']):6s} on listener-no/other {f(d['n'] + d['o'])}")
if moan: print(f"moan head on the 10 'crying' clips (all moans): fires {sum(x >= a.thr for x in moan)}/{len(moan)}"); res["moan_on_crying_clips"] = f"{sum(x >= a.thr for x in moan)}/{len(moan)}"
json.dump(res, open(Path(a.ckpt).parent / "listen_v1_eval.json", "w"), indent=1)
