# Default stand-in breath sets for generate_t2a_v1.py --breath-voice: the clips in the story renders Alosh approved (11-10)
import json, shutil
from pathlib import Path
B = Path(r"D:\t2a\t2av2"); OUT = B / "breaths_default"
SETS = {"female/raw": (B / "breaths_raw/soundkitten", ["exhale_04.wav", "inhale_13.wav", "inhale_14.wav", "inhale_16.wav", "exhale_11.wav", "exhale_14.wav"]),
        "female/cued": (B / "breaths_cued/women", ["inhale_c05.wav", "exhale_c07.wav"]),
        "male/raw": (B / "breaths_raw/Qarnivore", ["inhale_06.wav", "inhale_07.wav", "inhale_14.wav", "exhale_04.wav", "inhale_18.wav", "inhale_19.wav", "inhale_22.wav", "inhale_25.wav"]),
        "male/cued": (B / "breaths_cued/Qarnivore", ["exhale_c00.wav", "inhale_c00.wav"])}
for k, (src, files) in SETS.items():
    d = OUT / k; d.mkdir(parents=True, exist_ok=True)
    rows = {r["file"]: r for r in json.loads((src / "breaths.json").read_text())}
    for f in files: shutil.copy2(src / f, d / f)
    (d / "breaths.json").write_text(json.dumps([{**rows[f], "from": src.name} for f in files], indent=1))
    (d / "accepted.txt").write_text("".join(f"{f}  # approved by ear in the story renders (11-10)\n" for f in files))
    print(k, len(files))
