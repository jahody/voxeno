"""Acoustic end-to-end test on JERRY's real speakers and mic, in VoiceMode's real converse code with the add-ons.

Claude's replies come from the speakers as usual; a simulated user (am_adam from the speech server) is played from the
same speakers at scripted moments (with sd.play, so it is not in the echo reference: to the add-ons it is a person
in the room). Unlike fluid_sim.py this has a real echo path, room reverb and real device timing.

Per scenario: time to Claude's first audio, how long after the user's last word converse returned, the transcript.
Times "at the mic" add the measured ~0.3 s speaker-to-mic delay to the moment a clip was started.
Usage: uvx --from voice-mode python -I -u fluid_live.py [scenario ...] [--user-gain=1.6]"""
import asyncio, os, pathlib, sys, threading, time
sys.stdout.reconfigure(errors="replace")
import numpy as np

os.environ["VOXENO_SPEAKER"] = "0"           # the simulated user is not the enrolled voice
HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))
from scipy import signal  # noqa: F401  (the start command's preload)
import httpx
import sounddevice as sd
import voxeno_fluid  # noqa: F401
import voxeno_bargein as vb
from voice_mode.tools import converse as cv

SR = 24000
MIC_DELAY = 0.30
GAIN = float(next((a.split("=")[1] for a in sys.argv if a.startswith("--user-gain=")), "1.6"))
TOM = "http://tom:8000/v1"
_cache = {}


def voice(text):
    if text not in _cache:
        pcm = np.frombuffer(httpx.post(TOM + "/audio/speech", timeout=60, json={
            "model": "tts-1", "voice": "am_adam", "response_format": "pcm", "input": text}).content, np.int16)
        u = pcm.astype(np.float32)
        loud = np.abs(u) > 0.05 * np.abs(u).max()
        u *= GAIN * 3000.0 / np.sqrt(np.mean(u[loud] ** 2))     # Claude's TTS is ~3000 RMS
        _cache[text] = (np.clip(u, -32000, 32000).astype(np.int16), np.where(loud)[0][-1] / SR)
    return _cache[text]


class Watch:
    """First write and end of the next reply, from the barge-in add-on's session."""

    def __init__(self):
        self.first = None; self.end = None; self.cut = False
        self.ev_first = threading.Event(); self.ev_end = threading.Event()
        old = vb._active
        threading.Thread(target=self._run, args=(old,), daemon=True).start()

    def _run(self, old):
        s = None
        while s is None:
            a = vb._active or vb._handover
            if a is not None and a is not old and a.t_write0 is not None:
                s = a
            time.sleep(0.005)
        self.first = s.t_write0; self.ev_first.set()
        while s.t_end is None:
            time.sleep(0.005)
        self.end = s.t_end; self.cut = s.triggered; self.ev_end.set()


def user_says(w, parts, after, delay):
    clips = [voice(p) if isinstance(p, str) else p for p in parts]
    info = {}

    def run():
        (w.ev_end if after == "end" else w.ev_first).wait(120)
        t = (w.end if after == "end" else w.first) + delay
        info["start_mic"] = t + MIC_DELAY
        for c in clips:
            if isinstance(c, float):
                t += c; continue
            u, last = c
            while time.perf_counter() < t:
                time.sleep(0.002)
            sd.play(u, SR)
            info["last_word_mic"] = t + last + MIC_DELAY
            t += len(u) / SR
        sd.wait()
    threading.Thread(target=run, daemon=True).start()
    return info


SHORT = "I can do that now. It takes about a minute. Should I go ahead?"
LONG = ("Here is a longer update so there is time to interrupt me. I measured the delays of each voice turn, "
        "compared the chimes with the pause detection, and checked how fast the speech server on the desktop "
        "answers. Most of the time goes into the chimes and the silence detection, while the server itself is quick.")
SCENARIOS = {
    "quiet": (SHORT, [], "end", 0, 6),
    "answer": (SHORT, ["Yes, please go ahead and do that."], "end", 0.4, 20),
    "quick": ("Ready?", ["Yes."], "end", 0.3, 20),
    "pause": (SHORT, ["I think we should", 1.2, "move the speech server to the desktop."], "end", 0.4, 20),
    "interrupt": (LONG, ["Wait, stop. I have a question about the chimes."], "first", 3.0, 20),
    "early": (LONG, ["Wait, stop. I have a question about the chimes."], "first", 1.0, 20),
    "quietlong": (LONG, [], "end", 0, 5),
    "speakonly": (LONG, ["Wait, stop. I have a question about the chimes."], "first", 3.0, 20, False),
}


async def converse(msg, wait=True, listen_max=20):
    fn = getattr(cv.converse, "fn", cv.converse)
    return await fn(message=msg, wait_for_response=wait, metrics_level="summary", listen_duration_max=listen_max)


async def scenario(name):
    msg, parts, after, delay, listen_max, *rest = SCENARIOS[name]
    wait = rest[0] if rest else True
    w = Watch()
    info = user_says(w, parts, after, delay) if parts else {}
    t_call = time.perf_counter()
    res = await converse(msg, wait, listen_max)
    t_ret = time.perf_counter()
    heard = (res.split("|")[0].replace("Voice response:", "").strip() if wait
             else res.split("said:")[-1].strip() if "said:" in res else res[:60])
    line = f"{name:9} first audio {(w.first or t_call) - t_call:4.2f}s (write)"
    if "last_word_mic" in info:
        line += f" | returned {t_ret - info['last_word_mic']:+.2f}s after the user's last word"
    if w.cut and "start_mic" in info:
        line += f" | speech cut {w.end - info['start_mic']:+.2f}s after the user started (at the mic)"
    print(f"{line} | heard: {heard[:90]!r}", flush=True)
    await asyncio.sleep(3.0)


async def late(name, think):
    """'Sounds good.' ... 1 s ... more: the second message must not be spoken."""
    w = Watch()
    info = user_says(w, ["Sounds good.", 1.0, "Can you also check the logs on the desktop?"], "end", 0.4)
    r1 = await converse(SHORT)
    await asyncio.sleep(think)
    w2 = Watch()
    t_call = time.perf_counter()
    r2 = await converse("Great, I will start with that now.", True, 8)
    t2 = time.perf_counter()
    print(f"{name:9} 1st: {r1.split('|')[0].strip()[:50]!r} | Claude thinks {think:.0f}s | 2nd spoken: "
          f"{w2.first is not None} | 2nd returned {t2 - t_call:.2f}s after the call | {r2[:170]!r}", flush=True)
    await asyncio.sleep(3.0)


async def main():
    httpx.get("http://tom:8001/start", timeout=150)
    names = [a for a in sys.argv[1:] if not a.startswith("-")] or list(SCENARIOS) + ["late"]
    for n in names:
        for p in (SCENARIOS[n][1] if n in SCENARIOS else ["Sounds good.", "Can you also check the logs on the desktop?"]):
            if isinstance(p, str):
                voice(p)
    print(f"== acoustic test, user gain {GAIN}", flush=True)
    await converse("Okay.", False)              # warm up: prefetch and keep-warm need one reply first
    await asyncio.sleep(2.0)
    for n in names:
        if n == "late":
            await late(n, 4.0)
        else:
            await scenario(n)
    os._exit(0)


asyncio.run(main())
