import os
from huggingface_hub import hf_hub_download
from concurrent.futures import ThreadPoolExecutor
W = os.path.expanduser("~/alosh/t2a")
ps = [l.strip() for l in open(f"{W}/asmr_bg.txt") if l.strip()]
def g(p):
    try: hf_hub_download("aoxo/t2a-accents", p, repo_type="dataset", local_dir=f"{W}/asmr_bg")
    except Exception as e: print("fail", p, e)
with ThreadPoolExecutor(4) as ex: list(ex.map(g, ps))
print("ASMR_DONE", len(ps))
