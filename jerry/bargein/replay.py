"""Replay debug sessions (VOXENO_BARGEIN_DEBUG=<folder> npz files) through the add-on's own Pipeline, optionally with
a simulated user mixed into the mic, to compare variants offline on real JERRY recordings.

For each session and variant it prints the echo removal (ERLE) over time, false triggers on the recording as it was,
and the trigger delay for a user voice (am_adam from the speech server) added at several onsets and levels.
Warm start uses the saved filter, or with --train <npz> the filter learnt on that session (cold, robust).
Usage: uvx --from voice-mode python -I -u replay.py <npz or folder>... [--train <npz>]"""
import glob, os, sys, pathlib
import numpy as np
os.environ["VOXENO_BARGEIN"] = "0"            # import the classes only, don't patch anything
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import voxeno_bargein as vb

SR, BLOCK = vb.SR, vb.BLOCK
CACHE = pathlib.Path(os.environ.get("TEMP", ".")) / "voxeno_replay_user.npy"
VARIANTS = [("robust 9/11", dict(robust=True, need=9, window=11, fresh_vad=False)),
            ("fresh VAD 9/11", dict(robust=True, need=9, window=11, fresh_vad=True)),
            ("fresh VAD 7/9", dict(robust=True, need=7, window=9, fresh_vad=True))]
ONSETS, LEVELS = (3.0, 6.0, 9.0), (200.0, 500.0, 1200.0)
_opt = {a.split("=")[0]: a.split("=")[1] for a in sys.argv[1:] if a.startswith("--") and "=" in a}
if "--onsets" in _opt:
    ONSETS = tuple(float(v) for v in _opt["--onsets"].split(","))
if "--levels" in _opt:
    LEVELS = tuple(float(v) for v in _opt["--levels"].split(","))
if "--arm" in _opt:
    vb.ARM_AFTER = float(_opt["--arm"])
ALIGNED_AT = float(_opt["--aligned-at"]) if "--aligned-at" in _opt else None
if "--variants" in _opt:
    _names = _opt["--variants"].split(",")   # user RMS at the mic, raw int16 units (echo is ~150-250)


if "--variants" in _opt:
    VARIANTS = [v for v in VARIANTS if v[0] in _names]


def user_voice(text):
    if CACHE.exists():
        return np.load(CACHE)
    import httpx
    pcm = np.frombuffer(httpx.post("http://tom:8000/v1/audio/speech", timeout=60, json={
        "model": "tts-1", "voice": "am_adam", "response_format": "pcm", "input": text}).content, np.int16)
    u = pcm.astype(np.float32)
    voiced = u[np.abs(u) > 0.05 * np.abs(u).max()]
    u /= np.sqrt(np.mean(voiced ** 2))         # unit RMS over the voiced part
    np.save(CACHE, u)
    return u


def load(f):
    z = np.load(f)
    F = z["frames"]
    aligned_at = float(F[np.argmax(F[:, 8] > 0), 0]) if len(F) and F[:, 8].any() else 1.0
    return z["mic"].astype(np.float32), z["ref"], int(z["offset"]), aligned_at


def run(mic, ref, offset, W0, aligned_at, robust, need, window, want_filter=False, fresh_vad=False):
    """Returns (frames [(played, erle, hit)], first trigger time in reference seconds or None)."""
    p = vb.Pipeline(None, robust=robust, need=need, window=window, fresh_vad=fresh_vad)
    p.reset(W0)
    aligned, frames, trig = False, [], None
    end = len(ref) / SR
    for i0 in range(0, len(mic) - BLOCK + 1, BLOCK):
        r0 = i0 - offset
        played = max(0, r0) / SR
        if played > end:
            break
        if not aligned and played >= aligned_at:       # live: alignment measured ~1 s in, statistics reset
            p.reset(p.aec.W if W0 is not None else None); aligned = True
        r = np.zeros(BLOCK, np.float32)
        a, b = max(r0, 0), min(r0 + BLOCK, len(ref))
        if b > a:
            r[a - r0:b - r0] = ref[a:b]
        _, hit = p.block(mic[i0:i0 + BLOCK].astype(np.float32), r, adapt=aligned)
        if hit is None:
            continue
        erle = p.erle()
        frames.append((played, erle, hit))
        if (trig is None and hit and aligned and played >= vb.ARM_AFTER and erle >= vb.MIN_ERLE
                and played <= end - 0.3):
            trig = played
    return (frames, trig, p.aec.W) if want_filter else (frames, trig)


def erle_at(frames, t):
    return next((e for (pl, e, _) in frames if pl >= t), float("nan"))


def main():
    argv = sys.argv[1:]
    train = None
    if "--train" in argv:
        k = argv.index("--train"); train = argv[k + 1]; del argv[k:k + 2]
    args = [a for a in argv if not a.startswith("--")]
    argv = [a for a in argv if not (a.startswith("--") and "=" in a)]
    files = []
    for a in args:
        files += sorted(glob.glob(os.path.join(a, "bargein_*.npz"))) if os.path.isdir(a) else [a]
    user = user_voice("Wait, stop. I have a question about the chimes.")
    W0 = np.load(vb.FILTER_FILE) if os.path.exists(vb.FILTER_FILE) else None
    if train:
        m, r, o, a = load(train)
        W0 = run(m, r, o, None, a, robust=True, need=9, window=11, want_filter=True)[2]
        print(f"warm filter: learnt on {pathlib.Path(train).name}")
    for f in files:
        mic, ref, offset, aligned_at = load(f)
        if ALIGNED_AT is not None:
            aligned_at = ALIGNED_AT
        print(f"\n== {pathlib.Path(f).name}: {len(ref) / SR:.1f}s of speech, offset {offset}, aligned at {aligned_at:.2f}s")
        for start in ("cold", "warm"):
            if start == "warm" and W0 is None:
                continue
            for name, kw in VARIANTS:
                w = W0 if start == "warm" else None
                frames, trig = run(mic, ref, offset, w, aligned_at, **kw)
                erles = " ".join(f"{erle_at(frames, t):5.1f}" for t in (1.5, 2, 3, 5, 8, 10, 12))
                low = [pl for (pl, e, _) in frames if pl > 3 and e < vb.MIN_ERLE]
                quiet = f"FALSE TRIGGER at {trig:.2f}s" if trig is not None else "no trigger"
                res = []
                for t_on in ONSETS:
                    if t_on + 1.5 > len(ref) / SR:
                        continue
                    for lev in LEVELS:
                        m2 = mic.copy(); i = int(t_on * SR) + offset
                        seg = user[:len(m2) - i] * lev; m2[i:i + len(seg)] += seg
                        _, tr = run(m2, ref, offset, w, aligned_at, **kw)
                        res.append("miss" if tr is None else ("FALSE" if tr < t_on - 0.05 else f"{tr - t_on:+.2f}"))
                print(f"  {start:4} {name:13} ERLE@1.5/2/3/5/8/10/12s {erles} | <{vb.MIN_ERLE:.0f} dB after 3s: "
                      f"{len(low) * 0.03:4.1f}s | {quiet:22} | user@{'/'.join(f'{t:.0f}' for t in ONSETS)}s "
                      f"x {'/'.join(f'{l:.0f}' for l in LEVELS)}: {' '.join(res)}", flush=True)


main()
