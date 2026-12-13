import json, os
W = os.path.expanduser("~/alosh/t2a"); n = 0
for l in open(f"{W}/nv/emogator/meta.jsonl"):
    f = json.loads(l)["file"]; dst = f"{W}/nv/emogator/{f}"; src = f"{W}/nv_src/emogator/data/mp3/{os.path.basename(f)}"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.lexists(dst) and os.path.exists(src): os.symlink(src, dst); n += 1
print("linked", n)
