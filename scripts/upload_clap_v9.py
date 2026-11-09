"""Upload CLAP v9 to aoxo/clap-ft-data v9_ckpt/ (never any other folder): best/, eval outputs, logs, compare + README.
  upload_clap_v9.py            v9_ckpt/ from ft/
  upload_clap_v9.py speech     v9_speech_ckpt/ from ft_speech/ (the rerun on a v9-base that saw speech/)"""
import sys
from pathlib import Path
from huggingface_hub import HfApi, CommitOperationAdd
TAG = sys.argv[1] if len(sys.argv) > 1 else ""; S = f"_{TAG}" if TAG else ""; NEW = "v9s" if TAG else "v9"
api = HfApi(); R = "aoxo/clap-ft-data"; W = Path("D:/t2a/clap_v9"); D = f"v9{S}_ckpt"
assert not any(f.startswith(f"{D}/") for f in api.list_repo_files(R, repo_type="dataset")), f"{D} exists"
api.upload_folder(repo_id=R, repo_type="dataset", folder_path=str(W / f"ft{S}" / "best"), path_in_repo=f"{D}/best",
                  commit_message=f"CLAP {NEW}: v9-base{S.replace('_', ' + ')} fine-tuned on soundgasm with v8.6's recipe")
ops = [(W / f"ft{S}" / "eval.jsonl", f"{D}/eval.jsonl"), (Path(f"D:/t2a/logs/{NEW}.log"), f"{D}/logs/train.log"),
       (W / "code" / f"README_{NEW}.md", f"{D}/README.md"), (W / f"compare_{NEW}.md", f"{D}/compare.md"),
       (W / "code" / "run_clap_v9.py", f"{D}/run_clap_v9.py")]
for name in (NEW, f"{NEW}base"):
    for s in ("val", "test"): ops.append((W / f"eval_{name}" / f"preds_{s}.npz", f"{D}/eval_{name}/preds_{s}.npz"))
for name in (NEW, f"{NEW}base", "v9", "v9base", "v86"):
    ops.append((W / f"events{S}_{name}" / "preds_events_test.npz", f"{D}/events_{name}/preds_events_test.npz"))
ops = [(p, l) for p, l in ops if p.exists()]
api.create_commit(R, repo_type="dataset", operations=[CommitOperationAdd(l, str(p)) for p, l in ops], commit_message=f"{NEW} logs and eval")
print(sorted(f for f in api.list_repo_files(R, repo_type="dataset") if f.startswith(f"{D}/")))
print("UPLOAD_DONE")
