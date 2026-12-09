#!/usr/bin/env python3
"""Stem mixer: layer clean single-sound stems (and a voice bed) into 10 s training clips whose labels and spans are known.

The idea is the one AudioShake-style separation data uses: record (or find) each sound on its own, then build an endless
stream of mixtures in which every source's level, start and end are chosen by us, so the labels are exact. Here the mixes
feed the CLAP-ASMR classifier (train_clap_v8.py --stems); with --write-sources the per-source tracks are written too, so
the same mixes can later train a separation or timing model.

Inputs
  stems   jsonl rows: {path, leaf, uid, licence, [legacy], [start_ms, end_ms], [split]} - one sound, no voice
          (stem_inventory.py writes stems_pool.jsonl; stems_open.jsonl / stems_alosh.jsonl use the same fields)
  voices  jsonl rows: {path, uid, labels | y+m}: speech clips with no physical sound (people's speech rows, as
          --voice-mix already uses); their labels are copied onto the voice lane.

One mix
  1. 1-4 sounds (weights --n-sounds), each from a different leaf, leaves drawn with p ~ count^--balance (0 = uniform).
  2. Each sound gets a length (short event 0.3-3 s or long bed 3-10 s), a random start, a cut from the stem's active
     region (looped with a crossfade if the cut is longer than the stem), 5-40 ms fades and a level 0..-15 dB below the
     loudest sound.
  3. With probability --voice, a voice bed goes under them; the loudest sound sits --sound-vs-voice dB against the voice
     (-12..+6, the same range as --voice-mix).
  4. Optional noise floor (pink noise -70..-50 dBFS), then the whole mix is set to -35..-20 dBFS RMS and kept under 0.99 peak.
Spans: each source's own envelope after placement - 50 ms frames within --span-db of that source's peak, gaps under
300 ms merged. A label is positive when its spans add up to >= 150 ms. Spans use ASMR Board's timeline shape
[{label, start_ms, end_ms, lane}] (+ leaf, source and licence).

  python stem_mixer.py --stems D:/t2a/stems/stems_pool.jsonl --voices D:/t2a/stems/voices_pool.jsonl --n 50 --out D:/t2a/stems/mix_demo
"""
from __future__ import annotations
import argparse, io, json, math, os, random, sys, threading
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fuse_labels import LABELS

SR = 48000
ONTOLOGY = Path(__file__).resolve().parents[1] / "ontology" / "ontology_v2.json"
EXTRA_LEAVES = {"finger_flicking_snapping": "something else", "comb_card_riffling": "something else",
                "sex_slapping_intercourse": "something else", "wet_sounds_fingering_stroking": "something else",
                "vibrator": "something else", "gagging_oral_sex": "something else"}   # gold-2 kit leaves past ontology v2.1
NOT_SOUNDS = {"silence", "other", "background_music"}     # never laid as a sound (silence stems become noise beds)


def leaf_legacy(path: Path | None = None) -> dict[str, str]:
    p = path or ONTOLOGY
    m = dict(EXTRA_LEAVES)
    if p.exists():
        m.update({n["id"]: n["legacy_label"] for n in json.loads(p.read_text())["nodes"] if not n.get("group")})
        return m
    # worktrees carry neither ontology/ nor data/: fall back to the gold-2 menu up the tree (leaf -> legacy). Without
    # either, every leaf would silently become "something else" (it did on 2026-12-03), so fail loudly instead.
    gold = next((d / "data" / "gold" / "asmr_gold_2.leaves.json" for d in Path(__file__).resolve().parents
                 if (d / "data" / "gold" / "asmr_gold_2.leaves.json").exists()), None)
    if gold is None: raise FileNotFoundError(f"no ontology at {p} and no data/gold/asmr_gold_2.leaves.json up the tree")
    m.update({l["leaf"]: l["legacy"] for l in json.loads(gold.read_text()) if l["leaf"] != "other"})
    return m


def load_audio(path: str, sr: int = SR) -> np.ndarray:
    """Any soundfile-readable file -> mono float32 at sr, no tiling or padding."""
    import soundfile as sf
    from scipy.signal import resample_poly
    p = os.path.abspath(path)
    if "#" in path and not os.path.exists(p): raise ValueError("tar members are not supported")
    if os.name == "nt" and not p.startswith("\\\\?\\"): p = "\\\\?\\" + p
    with open(p, "rb") as fh: y, s = sf.read(io.BytesIO(fh.read()), dtype="float32", always_2d=True)
    y = y.mean(1)
    if s != sr:
        g = math.gcd(sr, s); y = resample_poly(y, sr // g, s // g).astype(np.float32)
    if y.size == 0: raise ValueError("empty")
    return y


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) + 1e-9 if x.size else 1e-9


def env_db(x: np.ndarray, hop: int) -> np.ndarray:
    n = len(x) // hop
    return 10 * np.log10(np.mean(x[:n * hop].reshape(n, hop).astype(np.float64) ** 2, axis=1) + 1e-12)


def spans_of(track: np.ndarray, span_db: float, sr: int = SR, gap_ms: int = 300, min_ms: int = 50) -> list[tuple[int, int]]:
    """[(start_ms, end_ms)] where the source is within span_db of its own peak (50 ms frames, short gaps merged)."""
    e = env_db(track, sr // 20)
    if e.size == 0 or e.max() < -100: return []
    on = e >= e.max() - span_db
    out = []
    i = 0
    while i < len(on):
        if on[i]:
            j = i
            while j < len(on) and on[j]: j += 1
            s, t = i * 50, j * 50
            if out and s - out[-1][1] < gap_ms: out[-1] = (out[-1][0], t)
            else: out.append((s, t))
            i = j
        else: i += 1
    return [(s, t) for s, t in out if t - s >= min_ms]


def pink(n: int, rng: np.random.Generator) -> np.ndarray:
    f = np.fft.rfftfreq(n); f[0] = f[1]
    s = (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))) / np.sqrt(f)
    y = np.fft.irfft(s, n).astype(np.float32)
    return y / rms(y)


@dataclass
class MixConfig:
    dur_s: float = 10.0
    n_sounds: tuple = (0.35, 0.35, 0.2, 0.1)     # P(1..4 sounds)
    balance: float = 0.3                         # leaf draw p ~ n_stems ** balance
    p_voice: float = 0.5
    sound_vs_voice: tuple = (-12.0, 6.0)
    rel_level: tuple = (-15.0, 0.0)
    p_long: float = 0.4                          # a sound is a long bed (3-10 s) rather than an event (0.3-3 s)
    p_noise: float = 0.5
    noise_dbfs: tuple = (-70.0, -50.0)
    mix_dbfs: tuple = (-35.0, -20.0)
    span_db: float = 30.0
    min_pos_ms: int = 150
    p_fx: float = 0.0                            # per sound: room reverb, spectral tilt, slow level drift (0 = the plain mixer)
    p_confuse: float = 0.0                       # a 2nd+ sound is drawn from the same acoustic family as the first
    tilt_db_oct: float = 4.0
    rt60: tuple = (0.15, 0.9)

    @classmethod
    def hard(cls, **kw):
        """A superset of the default mixes: more sounds, voices up to 24 dB louder, quieter sounds, room and mic colouring,
        and look-alike sounds layered together."""
        d = dict(n_sounds=(0.2, 0.3, 0.25, 0.15, 0.1), sound_vs_voice=(-24.0, 6.0), rel_level=(-20.0, 0.0), p_fx=0.5, p_confuse=0.3)
        d.update(kw); return cls(**d)


FAMILIES = [{"tapping", "scratching", "brushing", "microphone touching"}, {"crinkling", "paper rustling", "fabric rustling", "cutting"},
            {"liquid", "spraying", "sticky"}]


class StemMixer:
    def __init__(self, stems: list[dict], voices: list[dict] | None = None, cfg: MixConfig | None = None,
                 legacy_of: dict | None = None, labels: list[str] = LABELS, sr: int = SR, cache: int = 512):
        self.cfg, self.sr, self.labels = cfg or MixConfig(), sr, labels
        self.legacy_of = legacy_of or leaf_legacy()
        self.by_leaf: dict[str, list[dict]] = defaultdict(list); self.beds: list[dict] = []
        for r in stems:
            lf = r.get("leaf")
            if lf == "silence": self.beds.append(r); continue
            if not lf or lf in NOT_SOUNDS or (lf not in self.legacy_of and not r.get("legacy")): continue
            self.by_leaf[lf].append(r)
        self.leaves = sorted(self.by_leaf)
        self.leaf_leg = {l: self._legacy(self.by_leaf[l][0]) for l in self.leaves}
        w = np.array([len(self.by_leaf[l]) ** self.cfg.balance for l in self.leaves], float)
        self.p_leaf = w / w.sum() if len(w) else w
        self.voices = voices or []
        self._cache: OrderedDict = OrderedDict(); self._cap = cache; self._lock = threading.Lock()   # shared by feeder threads
        self.n = int(self.cfg.dur_s * sr)

    def _get(self, path: str) -> np.ndarray:
        with self._lock:
            if path in self._cache: self._cache.move_to_end(path); return self._cache[path]
        y = load_audio(path, self.sr)
        with self._lock:
            self._cache[path] = y
            while len(self._cache) > self._cap: self._cache.popitem(last=False)
        return y

    def _legacy(self, r: dict) -> str: return r.get("legacy") or self.legacy_of[r["leaf"]]

    def _cut(self, y: np.ndarray, r: dict, L: int, rng: random.Random) -> np.ndarray:
        """L samples from the stem's active region, looped with a 30 ms crossfade when the region is shorter."""
        s = int(r.get("start_ms", 0) * self.sr / 1000); t = int(r.get("end_ms", len(y) * 1000 / self.sr) * self.sr / 1000)
        a = y[s:t] if t - s > self.sr // 10 else y
        if len(a) >= L:
            o = rng.randrange(0, len(a) - L + 1); return a[o:o + L].copy()
        xf = min(int(0.03 * self.sr), len(a) // 4); out = a.copy()
        ramp = np.linspace(0, 1, xf, dtype=np.float32)
        while len(out) < L:
            if xf: out[-xf:] = out[-xf:] * (1 - ramp) + a[:xf] * ramp
            out = np.concatenate([out, a[xf:]])
        return out[:L]

    def _fade(self, x: np.ndarray, rng: random.Random) -> np.ndarray:
        for side in (0, 1):
            k = min(len(x) // 4, int(rng.uniform(0.005, 0.04) * self.sr))
            if k <= 0: continue
            r = np.linspace(0, 1, k, dtype=np.float32)
            if side == 0: x[:k] *= r
            else: x[-k:] *= r[::-1]
        return x

    def _fx(self, tr: np.ndarray, rng: random.Random, nrng: np.random.Generator) -> np.ndarray:
        """Room reverb (decaying-noise impulse response), a spectral tilt and a slow gain drift; the level of the active part is kept."""
        from scipy.signal import fftconvolve
        sr, n, c = self.sr, len(tr), self.cfg
        ref = rms(tr[np.abs(tr) > 0]) if np.any(tr) else 1.0
        if rng.random() < 0.7:                                  # reverb
            rt = rng.uniform(*c.rt60); t = np.arange(int(min(rt * 1.2, 1.2) * sr)) / sr
            ir = (nrng.standard_normal(len(t)) * np.exp(-6.9 * t / rt)).astype(np.float32); ir[0] = 1.0; ir /= np.sqrt((ir ** 2).sum())
            wet = fftconvolve(tr, ir)[:n].astype(np.float32); w = rng.uniform(0.15, 0.6)
            tr = (1 - w) * tr + w * wet
        if rng.random() < 0.7:                                  # mic / room colour
            f = np.fft.rfftfreq(n, 1 / sr); tilt = rng.uniform(-c.tilt_db_oct, c.tilt_db_oct)
            tr = np.fft.irfft(np.fft.rfft(tr) * 10 ** (tilt * np.log2(np.maximum(f, 100.0) / 1000.0) / 20), n).astype(np.float32)
        if rng.random() < 0.5:                                  # slow level drift, +-4 dB
            pts = nrng.uniform(-4, 4, int(n / sr) + 2); tr = tr * 10 ** (np.interp(np.arange(n) / sr, np.arange(len(pts)), pts) / 20).astype(np.float32)
        cur = rms(tr[np.abs(tr) > 1e-9]) if np.any(np.abs(tr) > 1e-9) else 1.0
        return (tr * (ref / max(cur, 1e-9))).astype(np.float32)

    def mix(self, rng: random.Random) -> tuple[np.ndarray, dict]:
        c, n, sr = self.cfg, self.n, self.sr
        k = 1 + int(np.searchsorted(np.cumsum(c.n_sounds), rng.random() * sum(c.n_sounds)))
        nrng = np.random.default_rng(rng.randrange(1 << 30))
        picked = list(nrng.choice(len(self.leaves), size=min(k, len(self.leaves)), replace=False, p=self.p_leaf))
        if c.p_confuse > 0 and len(picked) > 1:
            fam = next((f for f in FAMILIES if self.leaf_leg[self.leaves[picked[0]]] in f), None)
            for q in range(1, len(picked)):
                if fam and rng.random() < c.p_confuse:
                    opts = [i for i, l in enumerate(self.leaves) if self.leaf_leg[l] in fam and i not in picked
                            and self.leaf_leg[l] != self.leaf_leg[self.leaves[picked[0]]]]
                    if opts: picked[q] = opts[rng.randrange(len(opts))]
        tracks, meta = [], []
        for lane, li in enumerate(picked):
            leaf = self.leaves[li]; pool = self.by_leaf[leaf]
            for _ in range(4):                                  # a few retries on unreadable files
                r = pool[rng.randrange(len(pool))]
                try: y = self._get(r["path"]); break
                except Exception: r = None
            if r is None: continue
            L = int((rng.uniform(3.0, c.dur_s) if rng.random() < c.p_long else rng.uniform(0.3, 3.0)) * sr); L = min(L, n)
            ref = rms(y)
            for _ in range(3):                                  # a cut that lands in the stem's silence would be pure noise
                seg = self._fade(self._cut(y, r, L, rng), rng)
                if np.abs(seg).max() > 1e-4 and rms(seg) >= 0.03 * ref: break
            else: continue
            on = rng.randrange(0, n - L + 1)
            tr = np.zeros(n, np.float32); tr[on:on + L] = seg / rms(seg[np.abs(seg) > 0])
            tr *= 10 ** (rng.uniform(*c.rel_level) / 20)
            if c.p_fx > 0 and rng.random() < c.p_fx: tr = self._fx(tr, rng, nrng)
            tracks.append(tr); meta.append({"leaf": leaf, "legacy": self._legacy(r), "uid": r.get("uid"), "licence": r.get("licence"), "lane": lane})
        if not tracks: raise ValueError("no usable sound in this draw")
        voice_row = None
        if self.voices and rng.random() < c.p_voice and tracks:
            for _ in range(4):
                v = self.voices[rng.randrange(len(self.voices))]
                try: vy = self._get(v["path"]); break
                except Exception: v = None
            if v is not None:
                L = min(n, len(vy)) if rng.random() < 0.5 else n
                seg = self._fade(self._cut(vy, {}, L, rng), rng); on = rng.randrange(0, n - L + 1)
                if not np.any(seg): v = None
            if v is not None:
                vt = np.zeros(n, np.float32); vt[on:on + L] = seg / rms(seg)
                if c.p_fx > 0 and rng.random() < c.p_fx * 0.5: vt = self._fx(vt, rng, nrng)
                loud = max(rms(t[np.abs(t) > 0]) for t in tracks)
                vt *= loud * 10 ** (-rng.uniform(*c.sound_vs_voice) / 20)
                tracks.append(vt); voice_row = v
                meta.append({"leaf": None, "legacy": None, "uid": v.get("uid"), "licence": v.get("licence"), "lane": len(meta), "voice": True})
        mixd = np.sum(tracks, axis=0) if tracks else np.zeros(n, np.float32)
        if self.beds and rng.random() < c.p_noise * 0.5:
            b = self.beds[rng.randrange(len(self.beds))]
            try: mixd = mixd + self._cut(self._get(b["path"]), b, n, rng) / max(rms(mixd), 1e-6) * rms(mixd) * 0.05
            except Exception: pass
        target = 10 ** (rng.uniform(*c.mix_dbfs) / 20); g = target / rms(mixd)
        if rng.random() < c.p_noise:
            mixd = mixd + pink(n, nrng) * 10 ** (rng.uniform(*c.noise_dbfs) / 20) / g
        g = target / rms(mixd); g = min(g, 0.99 / (np.abs(mixd).max() + 1e-9))
        out = (mixd * g).astype(np.float32)
        if not np.isfinite(out).all(): raise ValueError("non-finite mix")   # callers skip it; one NaN clip would poison training
        # labels: spans per source on its own lane, legacy and leaf targets
        y = np.zeros(len(self.labels), np.float32); m = np.ones(len(self.labels), np.float32)
        spans, leaves = [], set()
        for tr, mt in zip(tracks, meta):
            sp = spans_of(tr, c.span_db, sr)
            if mt.get("voice"):
                vy_, vm_ = self._voice_targets(voice_row)
                for j, lab in enumerate(self.labels):
                    if vy_[j] >= 0.5:
                        y[j] = 1.0
                        spans += [{"label": lab, "start_ms": s, "end_ms": t, "lane": mt["lane"], "source": mt["uid"], "approx": True} for s, t in sp]
                    elif vm_[j] == 0 and y[j] < 1: m[j] = 0.0     # the voice row never said: unknown
                continue
            if sum(t - s for s, t in sp) < c.min_pos_ms: continue
            j = self.labels.index(mt["legacy"]); y[j] = 1.0; m[j] = 1.0; leaves.add(mt["leaf"])
            spans += [{"label": mt["legacy"], "leaf": mt["leaf"], "start_ms": s, "end_ms": t, "lane": mt["lane"],
                       "source": mt["uid"], "licence": mt["licence"]} for s, t in sp]
        if "silence / room tone" in self.labels and spans:        # something is sounding: room tone alone is a known no
            j = self.labels.index("silence / room tone"); y[j] = 0.0; m[j] = 1.0
        info = {"spans": spans, "y": y, "m": m, "leaves": sorted(leaves),
                "labels": [l for j, l in enumerate(self.labels) if y[j] >= 0.5], "tracks": tracks, "gain": g}
        return out, info

    def _voice_targets(self, v: dict) -> tuple[np.ndarray, np.ndarray]:
        if "y" in v:
            return np.asarray(v["y"], np.float32), np.asarray(v.get("m", np.ones(len(self.labels))), np.float32)
        y = np.zeros(len(self.labels), np.float32); m = np.zeros(len(self.labels), np.float32)
        for l in v.get("labels") or ["whispering"]:
            if l in self.labels: y[self.labels.index(l)] = 1.0; m[self.labels.index(l)] = 1.0
        return y, m


def read_jsonl(paths, licences: set | None = None, train_only: bool = True) -> list[dict]:
    out = []
    for p in paths or []:
        for l in open(p, encoding="utf-8"):
            r = json.loads(l)
            if train_only and r.get("split", "train") != "train": continue
            if licences and r.get("licence") not in licences: continue
            out.append(r)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stems", nargs="+", required=True); ap.add_argument("--voices", nargs="*", default=[])
    ap.add_argument("--licences", default="", help="comma list of licence values to keep (empty: all)")
    ap.add_argument("--min-leaf-p", type=float, default=0.0, help="drop pool stems whose leaf head score is lower")
    ap.add_argument("--n", type=int, default=20); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--p-voice", type=float, default=0.5); ap.add_argument("--balance", type=float, default=0.3)
    ap.add_argument("--write-sources", action="store_true", help="also write each source's placed track (for separation)")
    ap.add_argument("--format", default="flac", choices=["flac", "wav"])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    import soundfile as sf
    lic = {x for x in a.licences.split(",") if x} or None
    stems = [r for r in read_jsonl(a.stems, lic) if (r.get("leaf_p") is None or r["leaf_p"] >= a.min_leaf_p)]
    mixer = StemMixer(stems, read_jsonl(a.voices, lic), MixConfig(p_voice=a.p_voice, balance=a.balance))
    print(f"{len(stems)} stems over {len(mixer.leaves)} leaves, {len(mixer.voices)} voices, {len(mixer.beds)} room-tone beds")
    rng = random.Random(a.seed)
    with open(a.out / "mixes.jsonl", "w", encoding="utf-8") as fh:
        for i in range(a.n):
            x, info = mixer.mix(rng)
            name = f"mix_{a.seed}_{i:06d}.{a.format}"; sf.write(a.out / name, x, SR)
            row = {"path": name, "dur_ms": int(len(x) / SR * 1000), "labels": info["labels"], "leaves": info["leaves"], "spans": info["spans"]}
            if a.write_sources:
                row["sources"] = []
                for k, tr in enumerate(info["tracks"]):
                    sn = f"mix_{a.seed}_{i:06d}_src{k}.{a.format}"; sf.write(a.out / sn, (tr * info["gain"]).astype(np.float32), SR); row["sources"].append(sn)
            fh.write(json.dumps(row) + "\n")
    print(f"wrote {a.n} mixes to {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
