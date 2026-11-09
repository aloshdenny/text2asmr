#!/usr/bin/env python3
"""Pod side: push a local folder to a Hub repo under a prefix.
  upload_hub.py events <base_ds_dir>                  -> aoxo/t2a-base-ds events/** (upload_large_folder, resumable)
  upload_hub.py ckpt <dir> <path_in_repo>             -> aoxo/clap-ft-data <path_in_repo>/ (never other folders)"""
import sys, time
from huggingface_hub import HfApi
api = HfApi()
what = sys.argv[1]
if what == "events":
    for k in range(5):
        try:
            api.upload_large_folder(repo_id="aoxo/t2a-base-ds", repo_type="dataset", folder_path=sys.argv[2],
                                    allow_patterns=["events/**"], num_workers=8, print_report=False); break
        except Exception as e: print("retry", repr(e)[:300], flush=True); time.sleep(60)
    print("UPLOAD_EVENTS_DONE", flush=True)
elif what == "ckpt":
    dst = sys.argv[3].strip("/")
    assert dst.startswith("v9"), dst
    api.upload_folder(repo_id="aoxo/clap-ft-data", repo_type="dataset", folder_path=sys.argv[2], path_in_repo=dst,
                      commit_message=f"{dst}: CLAP v9", ignore_patterns=["**/.cache/**"])
    print("UPLOAD_CKPT_DONE", dst, flush=True)
