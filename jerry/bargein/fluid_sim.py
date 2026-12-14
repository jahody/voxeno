"""Silent end-to-end test of a voice turn in VoiceMode's real converse code, with fake audio devices.

The speaker plays nothing but keeps real time (0.2 s buffer, drains on stop, drops its buffer on abort). The mic
hears room noise, an echo of the speaker (0.3 s later, -26 dB, short reverb) and a simulated user (am_adam from the
speech server) at scripted moments. TTS and STT are the real speech server on TOM, so timings are real.

Measures per scenario: time to Claude's first audio, how long after the user's last word converse returned, and
the transcript. --baseline runs stock VoiceMode (no voxeno add-ons) for comparison.
Usage: uvx --from voice-mode python -I -u fluid_sim.py [--baseline] [scenario ...]"""
import asyncio, os, pathlib, sys, tempfile, threading, time
import numpy as np

HERE = pathlib.Path(__file__).parent
sys.stdout.reconfigure(errors="replace")
BASELINE = "--baseline" in sys.argv
os.environ.setdefault("VOXENO_MODELS", os.path.join(os.environ.get("LOCALAPPDATA", ""), "voxeno", "models"))
os.environ["LOCALAPPDATA"] = tempfile.mkdtemp(prefix="voxeno_sim_")   # cold echo filter: the fake room isn't JERRY
if BASELINE:
    os.environ["VOXENO_FLUID"] = "0"; os.environ["VOXENO_BARGEIN"] = "0"
SR = 24000
SPK_GAIN, ECHO_DELAY = 0.05, 0.30
REVERB = [(0.0, 1.0), (0.007, 0.4), (0.023, 0.2), (0.051, 0.08)]
NOISE_RMS, USER_RMS = 8.0, 1000.0

import httpx
import sounddevice as sd

_RealOut, _RealIn = sd.OutputStream, sd.InputStream


class World:
    def __init__(self):
        self.t0 = time.perf_counter()
        self.spk = np.zeros(SR * 300, np.float32)
        self.usr = np.zeros(SR * 300, np.float32)
        self.lock = threading.Lock()
        self.first_write = None; self.play_end = None; self.aborted_at = None
        self.ev_first = threading.Event(); self.ev_end = threading.Event()
        self.rng = np.random.default_rng(1)

    def now(self):
        return int((time.perf_counter() - self.t0) * SR)

    def mic(self, i, n):
        out = self.rng.normal(0, NOISE_RMS, n).astype(np.float32) + self.usr[i:i + n]
        for d, g in REVERB:
            k = int((ECHO_DELAY + d) * SR)
            a = i - k
            if a + n > 0:
                seg = np.zeros(n, np.float32)
                lo = max(0, -a)
                seg[lo:] = self.spk[a + lo:a + n]
                out += SPK_GAIN * g * seg
        return out

    def add_user(self, at, pcm):
        i = int((at - self.t0) * SR)
        with self.lock:
            self.usr[i:i + len(pcm)] += pcm[:len(self.usr) - i]


W = None


class FakeOutputStream:
    BUF = 0.2

    def __init__(self, samplerate=SR, channels=1, dtype="int16", callback=None, blocksize=None, **kw):
        self.callback, self.blocksize, self.dtype = callback, blocksize or 2048, dtype
        self.cursor = None; self.active = False; self.thread = None; self.stopped = threading.Event()

    def start(self):
        self.active = True
        if self.callback is not None:
            self.thread = threading.Thread(target=self._pump, daemon=True); self.thread.start()

    def _place(self, x):
        now = W.now()
        if self.cursor is None or self.cursor < now:
            self.cursor = now
        n = len(x)
        W.spk[self.cursor:self.cursor + n] = x
        self.cursor += n

    def _pump(self):                                 # callback streams (VoiceMode's chimes)
        while not self.stopped.is_set():
            out = np.zeros((self.blocksize, 1), np.float32)
            try:
                self.callback(out, self.blocksize, None, None)
            except sd.CallbackStop:
                self._place(out[:, 0] * 32768); break
            self._place(out[:, 0] * 32768)
            while self.cursor - W.now() > self.BUF * SR:
                time.sleep(0.005)

    def write(self, data):
        x = np.asarray(data).reshape(-1).astype(np.float32)
        if W.first_write is None:
            W.first_write = time.perf_counter(); W.ev_first.set()
        self._place(x)
        while self.cursor - W.now() > self.BUF * SR:
            time.sleep(0.005)
        return False

    def stop(self):
        if self.cursor is not None:
            while W.now() < self.cursor:
                time.sleep(0.005)
            if self.callback is None:
                W.play_end = W.t0 + self.cursor / SR; W.ev_end.set()
        self.stopped.set(); self.active = False

    def abort(self):
        now = W.now()
        if self.cursor is not None and self.cursor > now:
            W.spk[now:self.cursor] = 0
            self.cursor = now
        if self.callback is None and W.aborted_at is None:
            W.aborted_at = time.perf_counter()
            W.play_end = W.aborted_at; W.ev_end.set()
        self.stopped.set(); self.active = False

    def close(self):
        self.stopped.set(); self.active = False

    def __enter__(self):
        self.start(); return self

    def __exit__(self, *a):
        self.stop(); self.close()


class FakeInputStream:
    def __init__(self, samplerate=SR, channels=1, dtype="int16", callback=None, blocksize=720, **kw):
        self.callback, self.blocksize = callback, blocksize
        self.stopped = threading.Event()

    def start(self):
        self.i = W.now()
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self):
        while not self.stopped.is_set():
            while W.now() < self.i + self.blocksize:
                time.sleep(0.003)
            x = np.clip(W.mic(self.i, self.blocksize), -32768, 32767).astype(np.int16).reshape(-1, 1)
            self.i += self.blocksize
            try:
                self.callback(x, self.blocksize, None, None)
            except Exception:
                break

    def stop(self):
        self.stopped.set()

    def close(self):
        self.stopped.set()

    def __enter__(self):
        self.start(); return self

    def __exit__(self, *a):
        self.stop()


sd.OutputStream, sd.InputStream = FakeOutputStream, FakeInputStream
W = World()
sys.path.insert(0, str(HERE))
if not BASELINE:
    import voxeno_fluid  # noqa: F401  (also loads voxeno_bargein)
from voice_mode.tools import converse as cv

TOM = "http://tom:8000/v1"
THINK = float(next((a.split("=")[1] for a in sys.argv if a.startswith("--think=")), "4"))
_cache = {}


def voice(text):
    if text not in _cache:
        pcm = np.frombuffer(httpx.post(TOM + "/audio/speech", timeout=60, json={
            "model": "tts-1", "voice": "am_adam", "response_format": "pcm", "input": text}).content, np.int16)
        u = pcm.astype(np.float32)
        loud = np.abs(u) > 0.05 * np.abs(u).max()
        u *= USER_RMS / np.sqrt(np.mean(u[loud] ** 2))
        last = np.where(loud)[0][-1]
        _cache[text] = (u, last / SR)                 # audio, time of its last sound
    return _cache[text]


def user_says(parts, after, delay):
    """parts: [(text or pause seconds)], spoken `delay` s after event `after` ('end' of Claude's audio / 'first')."""
    clips = [voice(p) if isinstance(p, str) else p for p in parts]
    info = {}

    def run():
        ev = W.ev_end if after == "end" else W.ev_first
        ev.wait(120)
        base = (W.play_end if after == "end" else W.first_write) + delay
        t = max(base, time.perf_counter() + 0.05)
        info["start"] = t
        for c in clips:
            if isinstance(c, float):
                t += c; continue
            u, last = c
            W.add_user(t, u); info["last_word"] = t + last; t += len(u) / SR
    threading.Thread(target=run, daemon=True).start()
    return info


SHORT = "I can do that now. It takes about a minute. Should I go ahead?"
LONG = ("Here is a longer update so there is time to interrupt me. I measured the delays of each voice turn, "
        "compared the chimes with the pause detection, and checked how fast the speech server on the desktop "
        "answers. Most of the time goes into the chimes and the silence detection, while the server itself is quick.")
SCENARIOS = {
    "answer": (SHORT, [("Yes, please go ahead and do that.")], "end", 0.4, 20),
    "quick": ("Ready?", ["Yes."], "end", 0.25, 20),
    "pause": (SHORT, ["I think we should", 1.2, "move the speech server to the desktop."], "end", 0.4, 20),
    "thinking": (SHORT, ["Let me think.", 1.4, "Yes, do it."], "end", 0.4, 20),
    "bargein": (LONG, ["Wait, stop. I have a question about the chimes."], "first", 3.0, 20),
    "silence": (SHORT, [], "end", 0, 6),
    "early": (LONG, ["Wait, stop. I have a question about the chimes."], "first", 1.0, 20),
    "speakonly": (LONG, ["Wait, stop. I have a question about the chimes."], "first", 3.0, 20, False),
    "backchannel": (LONG, ["Yeah."], "first", 3.0, 6),          # not an interruption: the reply must go on
    "repeat": (SHORT, ["Say that again."], "end", 0.4, 6),       # the message is spoken once more
}


async def scenario(name):
    global W
    msg, parts, after, delay, listen_max, *rest = SCENARIOS[name]
    wait = rest[0] if rest else True
    W2 = World(); W2.t0 = W.t0; W2.spk, W2.usr = W.spk, W.usr      # same timeline, fresh events
    W = W2
    info = user_says(parts, after, delay) if parts else {}
    fn = getattr(cv.converse, "fn", cv.converse)
    t_call = time.perf_counter()
    res = await fn(message=msg, wait_for_response=wait, metrics_level="summary", listen_duration_max=listen_max)
    t_ret = time.perf_counter()
    heard = (res.split("|")[0].replace("Voice response:", "").strip() if wait
             else res.split("said:")[-1].strip() if "said:" in res else res[:60])
    ttfa = (W.first_write - t_call) if W.first_write else float("nan")
    line = f"{name:9} first audio {ttfa:4.2f}s"
    if "last_word" in info:
        line += f" | returned {t_ret - info['last_word']:4.2f}s after the user's last word"
    if W.aborted_at and "start" in info:
        line += f" | speech cut {W.aborted_at - info['start']:4.2f}s after the user started"
    print(f"{line} | heard: {heard[:90]!r}", flush=True)
    if "-r" in sys.argv:
        print(f"    result: {res!r}"[:700], flush=True)
        print(f"    Claude's audio: {np.count_nonzero(np.abs(W.spk[int((t_call - W.t0) * SR):W.now()]) > 0) / SR:.1f}s "
              f"between the call and its return", flush=True)
    ep = getattr(sys.modules.get("voxeno_fluid"), "last", None)
    if ep is not None and ep.t0 and "last_word" in info and "-v" in sys.argv:
        lw = info["last_word"] - ep.t0
        print("    " + " | ".join(f"{t - lw:+.2f} {e} {d}" for t, e, d in ep.trace if t > lw - 1.5), flush=True)
        print(f"    record returned ~{(getattr(ep, 't_end', 0) or 0):.2f}; converse returned {t_ret - info['last_word']:+.2f}", flush=True)
    await asyncio.sleep(THINK)                        # Claude thinking before its next reply


async def two_turns(name, parts, think):
    """The user's first sentence reads finished, then they go on: Claude's next message must not be spoken."""
    global W
    W2 = World(); W2.t0 = W.t0; W2.spk, W2.usr = W.spk, W.usr
    W = W2
    info = user_says(parts, "end", 0.4)
    fn = getattr(cv.converse, "fn", cv.converse)
    r1 = await fn(message=SHORT, wait_for_response=True, metrics_level="summary", listen_duration_max=20)
    await asyncio.sleep(think)
    W3 = World(); W3.t0 = W.t0; W3.spk, W3.usr = W.spk, W.usr
    W = W3
    t_call = time.perf_counter()
    r2 = await fn(message="Great, I will start with that now.", wait_for_response=True, metrics_level="summary",
                  listen_duration_max=8)
    t2 = time.perf_counter()
    spoke = W.first_write is not None
    after = f"{t2 - info['last_word']:+.2f}s after the user's last word" if "last_word" in info else ""
    print(f"{name:9} 1st: {r1.split('|')[0].strip()[:60]!r} | Claude thinks {think:.1f}s | 2nd message spoken: "
          f"{spoke} | 2nd returned {t2 - t_call:.2f}s after the call, {after} | {r2[:150]!r}", flush=True)
    await asyncio.sleep(THINK)


async def after_update():
    """The user says something a few seconds after a spoken update, while Claude works: the next converse call
    must hand it over instead of speaking."""
    global W
    W2 = World(); W2.t0 = W.t0; W2.spk, W2.usr = W.spk, W.usr
    W = W2
    info = user_says(["Can you also check the logs on the desktop?"], "end", 4.0)
    fn = getattr(cv.converse, "fn", cv.converse)
    r1 = await fn(message="I am starting on that now.", wait_for_response=False, metrics_level="summary")
    await asyncio.sleep(12.0)                          # Claude works
    W3 = World(); W3.t0 = W.t0; W3.spk, W3.usr = W.spk, W.usr
    W = W3
    r2 = await fn(message="The first step is done.", wait_for_response=False, metrics_level="summary")
    print(f"update    1st: {r1[:50]!r} | 2nd message spoken: {W.first_write is not None} | {r2[:230]!r}", flush=True)
    await asyncio.sleep(THINK)


async def main():
    httpx.get("http://tom:8001/start", timeout=150)
    names = [a for a in sys.argv[1:] if not a.startswith("-")] or list(SCENARIOS)
    LATE = {"late_fast": (["Sounds good.", 1.0, "Can you also check the logs on the desktop?"], 0.3),
            "late_slow": (["Sounds good.", 1.0, "Can you also check the logs on the desktop?"], 5.0),
            "no_late": (["Sounds good."], 1.0)}
    if any(n in LATE for n in names):
        for p in {p for n in names if n in LATE for p in LATE[n][0] if isinstance(p, str)}:
            voice(p)
        print("== voxeno_fluid: the user goes on talking after a finished sentence", flush=True)
        for n in names:
            if n in LATE:
                await two_turns(n, *LATE[n])
        names = [n for n in names if n not in LATE]
        if not names:
            os._exit(0)
    voice("Can you also check the logs on the desktop?")
    for p in {p for n in names if n in SCENARIOS for p in SCENARIOS[n][1] if isinstance(p, str)}:
        voice(p)
    print(f"== {'stock VoiceMode' if BASELINE else 'voxeno_fluid + voxeno_bargein'}", flush=True)
    for n in names:
        if n == "update":
            await after_update()
        else:
            await scenario(n)
    os._exit(0)


asyncio.run(main())
