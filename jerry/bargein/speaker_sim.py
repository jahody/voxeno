"""The Endpointer with the voice check, silently: one synthetic voice is "the user", others talk too. No mic, no sound.

    uvx --with onnxruntime --from voice-mode==9.1.0 python -I -u speaker_sim.py
"""
import os, pathlib, sys, tempfile, time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ["VOXENO_SPEAKER_PROFILE"] = os.path.join(tempfile.mkdtemp(), "speaker.npy")
import httpx
import numpy as np

import voxeno_speaker as vs
import voxeno_turn as vt

SR, FRAME = 24000, 720
USER, OTHER = "am_michael", "bf_emma"


def tts(voice, text):
    r = httpx.post("http://tom:8000/v1/audio/speech", timeout=60,
                   json={"model": "tts-1", "voice": voice, "input": text, "response_format": "pcm"})
    r.raise_for_status()
    return np.frombuffer(r.content, np.int16)


v = vs.voiced(vt.to16k(tts(USER, "I was looking at the report this morning, and there are two things to change. "
                                 "The first is the title, and the second is the order of the charts.")))
e = np.sum([vs.embed(v[i:i + 48000]) for i in range(0, len(v) - 47999, 48000)], axis=0)
np.save(os.environ["VOXENO_SPEAKER_PROFILE"], (e / np.linalg.norm(e)).astype(np.float32))

import voxeno_fluid as vf


class Source:
    """Plays prepared audio as a microphone would, in real time; room noise when it runs out."""

    def __init__(self, parts, speaking=False):
        rng = np.random.default_rng(1)
        x = np.concatenate([p if isinstance(p, np.ndarray) else np.zeros(int(p * SR), np.int16) for p in parts])
        self.x = np.clip(x + rng.normal(0, 8, len(x)), -32768, 32767).astype(np.int16)
        self.rng, self.i, self.t0, self.speaking, self.dead = rng, 0, time.perf_counter(), speaking, False

    def read(self, timeout):
        wait = self.t0 + (self.i + 1) * FRAME / SR - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        f = self.x[self.i * FRAME:(self.i + 1) * FRAME]
        self.i += 1
        return f if len(f) == FRAME else self.rng.normal(0, 8, FRAME).astype(np.int16)

    def close(self):
        pass


stt = vf._Stt()
ask = tts(USER, "Can you also check the logs on the desktop?")
yes = tts(USER, "Yes.")
video = tts(OTHER, "Welcome back to the channel, everyone. Today we are looking at three new cameras.")
CASES = {                        # audio, does it start as an interruption, what TOM would say about English (None: ask it)
    "user": ([0.5, ask], False),
    "user, English": ([0.5, ask], False, 0.97),
    "user, Czech": ([0.5, ask], False, 0.03),
    "short Czech": ([0.5, tts(USER, "Come here, please.")], False, 0.03),
    "short yes": ([0.5, yes], False),
    "other only": ([0.5, video], False),
    "other, user": ([0.5, video, 1.5, ask], False),
    "user, other": ([0.5, ask, 0.2, video], False),
    "other cuts in": ([video], True),
    "user cuts in": ([ask], True),
    "alone, other": ([0.5, video], False),             # "alone": both checks are off, so everyone is heard
    "alone, Czech": ([0.5, ask], False, 0.03),
    "short, other": ([tts(OTHER, "It's better.")], True),
    "short, user": ([tts(USER, "It's better.")], True),
    "other: stop": ([tts(OTHER, "Stop.")], True),      # "stop" and "wait" always count
    "alone, short": ([tts(OTHER, "It's better.")], True),
    "echo cuts in": ([ask], True),                     # in "the user's" voice, so that only the words give it away
}
print("voice check:", "on" if vf.models()["spk"] is not None else "OFF")
for name, (parts, speaking, *en) in CASES.items():
    stt = vf._Stt()
    if en:
        stt.can_tell_language = True; stt.english = lambda audio, p=en[0]: p
    vf._spoken["pieces"] = ["I am done.", "Can you also check the logs on the desktop?", "Then we go on."] if "echo" in name else []
    vf.alone = lambda a=name.startswith("alone"): a
    ep = vf.Endpointer(stt, 3, 300, 600, 2000)
    src = Source(parts, speaking)
    audio, detected, spec = ep.run(src, 14.0)
    print(f"{name:14s} heard {detected!s:5s} {spec[0] if spec else None!r} | after {ep.trace[-1][0]:.1f} s", flush=True)
    for t, ev, d in ep.trace:
        print(f"      {t:5.2f} {ev:12s} {d}", flush=True)
os._exit(0)
