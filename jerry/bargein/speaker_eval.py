"""How well does the voice check tell the user from others, by length of speech, and how long does it take?

    uvx --with onnxruntime --from voice-mode==9.1.0 python -I -u speaker_eval.py <recording of the user, 24 kHz wav>

The user's speech is scored against a profile made from the other half of the recording (not the stored one, which
would have heard the test). The others are 10 synthetic voices from TOM. Those are cleaner than a person or a video in
the room, so treat the numbers for "others" as a first check, not a guarantee.
"""
import pathlib, sys, time, wave

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import httpx
import numpy as np

import voxeno_speaker as vs
import voxeno_turn as vt

TEXT = ("I was looking at the report this morning, and there are two things we should change before Friday. "
        "The first one is the title, and the second one is the order of the charts.")
VOICES = ["af_heart", "af_nova", "af_sky", "af_bella", "am_adam", "am_michael", "am_onyx", "bf_emma", "bm_george",
          "bm_lewis"]


def unit(v):
    return v / np.linalg.norm(v)


def profile(v):
    n = 3 * vs.SR16
    return unit(np.sum([vs.embed(v[i:i + n]) for i in range(0, len(v) - n + 1, n)], axis=0))


def windows(v, s):
    n = int(s * vs.SR16)
    return [v[i:i + n] for i in range(0, len(v) - n + 1, n)]


with wave.open(sys.argv[1]) as w:
    me = vs.voiced(vt.to16k(np.frombuffer(w.readframes(w.getnframes()), np.int16)))
half = len(me) // 2
A, B = me[:half], me[half:]
pa, pb = profile(A), profile(B)
others = []
for name in VOICES:
    r = httpx.post("http://tom:8000/v1/audio/speech", timeout=60,
                   json={"model": "tts-1", "voice": name, "input": TEXT, "response_format": "pcm"})
    r.raise_for_status()
    others.append(vs.voiced(vt.to16k(np.frombuffer(r.content, np.int16))))
print(f"user: {len(me) / vs.SR16:.1f} s of speech; others: {sum(map(len, others)) / vs.SR16:.0f} s, {len(VOICES)} voices")
print("seconds |  user: min   5%  median |  others: median  95%   max | user lost / others let in at 0.2, 0.3, 0.4")
for s in (0.6, 1.0, 1.5, 2.0, 3.0, 4.0):
    u = np.array([vs.embed(x) @ p for part, p in ((A, pb), (B, pa)) for x in windows(part, s)])
    o = np.array([vs.embed(x) @ pa for v in others for x in windows(v, s)])
    err = "  ".join(f"{np.mean(u < t):4.0%}/{np.mean(o >= t):4.0%}" for t in (0.2, 0.3, 0.4))
    print(f"{s:7.1f} | {u.min():10.2f} {np.percentile(u, 5):5.2f} {np.median(u):6.2f}  | {np.median(o):15.2f} "
          f"{np.percentile(o, 95):5.2f} {o.max():5.2f} | {err}", flush=True)
if vs.available():
    spk = vs.Speaker()
    for s in (1, 2, 4, 10):
        x = np.tile(me, 3)[:s * vs.SR16]
        t = [0.0] * 5
        for i in range(5):
            t0 = time.perf_counter(); spk.score(x); t[i] = (time.perf_counter() - t0) * 1000
        print(f"time for a {s} s turn: {np.median(t):.0f} ms")
