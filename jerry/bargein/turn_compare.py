"""Compare, offline, on recordings: the Endpointer's current voice detection (webrtcvad + noise floor) with Silero VAD,
and its end-of-turn rule (transcript "reads as finished") with Smart Turn.

For each recording it prints the stretches each detector calls speech, and for every pause of 0.3 s or more (by
Silero) what each end-of-turn method says about the turn so far: Smart Turn's probability 0.2 s into the pause, the
transcript from the speech server, and whether the rules call it finished.
Input: wav files, or VOXENO_BARGEIN_DEBUG npz files (the mic after Claude stopped; `file.npz@12.5` starts at 12.5 s).
Usage: uvx --from voice-mode==9.1.0 --with onnxruntime python -I -u turn_compare.py <wav or npz> ... [--no-stt]"""
import os, sys, wave, pathlib
import numpy as np
os.environ["VOXENO_FLUID"] = "0"; os.environ["VOXENO_BARGEIN"] = "0"
os.environ["VOXENO_VAD"] = "webrtc"; os.environ["VOXENO_SMART_TURN"] = "0"     # the Endpointer here is the old one
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import voxeno_fluid as vf
import voxeno_turn as vt

sys.stdout.reconfigure(errors="replace")
SR, FRAME = vf.SR, vf.FRAME


def load(arg):
    path, _, at = arg.partition("@")
    if path.endswith(".npz"):
        z = np.load(path)
        mic, ref, off = z["mic"], z["ref"], int(z["offset"])
        start = int(float(at) * SR) if at else ((off + len(ref) + int(0.05 * SR)) if off > 0 else 0)
        return mic[start:].astype(np.int16)
    w = wave.open(path); x = np.frombuffer(w.readframes(w.getnframes()), np.int16)
    if w.getframerate() != SR:
        from scipy.signal import resample_poly
        x = resample_poly(x.astype(np.float32), SR, w.getframerate()).astype(np.int16)
    return x[int(float(at) * SR):] if at else x


def stretches(flags, step, min_gap=0.3):
    """[(start_s, end_s)] of True runs, merging gaps shorter than min_gap."""
    out = []
    for i, f in enumerate(flags):
        if not f:
            continue
        t = i * step
        if out and t - out[-1][1] < min_gap:
            out[-1][1] = t + step
        else:
            out.append([t, t + step])
    return [(a, b) for a, b in out if b - a >= 0.09]


def fmt(st):
    return "  ".join(f"{a:.2f}-{b:.2f}" for a, b in st) or "(none)"


def main():
    files = [a for a in sys.argv[1:] if not a.startswith("--")]
    stt = None if "--no-stt" in sys.argv else vf._Stt()
    smart = vt.SmartTurn()
    for arg in files:
        x = load(arg)
        n = len(x) // FRAME
        ep = vf.Endpointer(None, 3, 300, 600, 2000)
        cur = [ep._classify(x[i * FRAME:(i + 1) * FRAME]) for i in range(n)]
        vad, rs, probs = vt.SileroVad(), vt.Resampler(), []
        for i in range(n):
            probs += vad.feed(rs(x[i * FRAME:(i + 1) * FRAME]))
        probs = np.array(probs)
        print(f"== {pathlib.Path(arg).name}  ({len(x) / SR:.1f}s)")
        print(f"   current, speech start (VAD and 2x floor): {fmt(stretches([s for s, _ in cur], 0.03))}")
        print(f"   current, turn stays open (VAD or 3x floor): {fmt(stretches([v for _, v in cur], 0.03))}")
        sil = stretches(probs > 0.5, 0.032)
        print(f"   Silero p>0.5: {fmt(sil)}")
        x16 = vt.to16k(x)
        if not sil:
            continue
        t_start = max(0.0, sil[0][0] - 0.3)
        for k, (a, b) in enumerate(sil):
            pause = (sil[k + 1][0] - b) if k + 1 < len(sil) else (len(x) / SR - b)
            cut = min(b + 0.2, len(x) / SR)
            p = smart.probability(x16[int(t_start * 16000):int(cut * 16000)])
            line = f"   pause at {b:5.2f}s for {pause:4.2f}s{'' if k + 1 < len(sil) else ' (end)'}: Smart Turn {p:.2f}"
            if stt is not None:
                text = stt.transcribe(x[int(t_start * SR):int(min(b + 0.3, len(x) / SR) * SR)])[0]
                need = vf.end_after_ms(text, 600)
                line += f" | rules: {'finished' if need == 600 else 'wait 1.5 s' if need else 'not finished'} | {text!r}"
            print(line)


main()
