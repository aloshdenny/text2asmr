"""Upload CLAP v9 to aoxo/clap-ft-data v9_ckpt/ (never any other folder): best/, eval outputs, logs, compare + README."""
from pathlib import Path
from huggingface_hub import HfApi, CommitOperationAdd
api = HfApi(); R = "aoxo/clap-ft-data"; W = Path("D:/t2a/clap_v9")
assert not any(f.startswith("v9_ckpt/") for f in api.list_repo_files(R, repo_type="dataset")), "v9_ckpt exists"
api.upload_folder(repo_id=R, repo_type="dataset", folder_path=str(W / "ft" / "best"), path_in_repo="v9_ckpt/best",
                  commit_message="CLAP v9: v9-base fine-tuned on soundgasm with v8.6's recipe")
ops = [(W / "ft" / "eval.jsonl", "v9_ckpt/eval.jsonl"), (Path("D:/t2a/logs/v9.log"), "v9_ckpt/logs/train.log"),
       (W / "code" / "README_v9.md", "v9_ckpt/README.md"), (W / "compare_v9.md", "v9_ckpt/compare.md"),
       (W / "code" / "run_v9.py", "v9_ckpt/run_v9.py")]
for name in ("v9", "v9base"):
    for s in ("val", "test"): ops.append((W / f"eval_{name}" / f"preds_{s}.npz", f"v9_ckpt/eval_{name}/preds_{s}.npz"))
for name in ("v9", "v9base", "v86"): ops.append((W / f"events_{name}" / "preds_events_test.npz", f"v9_ckpt/events_{name}/preds_events_test.npz"))
ops = [(p, l) for p, l in ops if p.exists()]
api.create_commit(R, repo_type="dataset", operations=[CommitOperationAdd(l, str(p)) for p, l in ops], commit_message="v9 logs and eval")
print(sorted(f for f in api.list_repo_files(R, repo_type="dataset") if f.startswith("v9_ckpt/")))
print("UPLOAD_DONE")
