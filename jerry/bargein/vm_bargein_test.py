"""End-to-end test in VoiceMode's real converse code path with the add-ons loaded as the start command loads them
(voxeno_fluid, which loads voxeno_bargein), on the real speakers and mic.
Mode 'interrupt': a simulated user (am_adam, not in the echo reference) talks 3 s into Claude's speech.
Mode 'quiet': nobody interrupts; the speech must play to the end.
Mode 'live': no simulated user; a person in the room talks over the speech.
Usage: python -u vm_bargein_test.py interrupt|quiet|live [gain]"""
import os, sys, time, threading, asyncio
if "live" not in sys.argv[1:2]:
    os.environ["VOXENO_SPEAKER"] = "0"           # the simulated user is not the enrolled voice
sys.path.insert(0, os.path.expanduser(r"~\.claude\hooks"))
from scipy import signal  # noqa: F401  (same preload as the real start command)
import numpy as np, httpx, sounddevice as sd
import voxeno_fluid  # noqa: F401  (the start command loads this; it loads voxeno_bargein too)
import voxeno_bargein as vb
from voice_mode.tools import converse as cv
mode = sys.argv[1] if len(sys.argv) > 1 else "interrupt"
gain = float(sys.argv[2]) if len(sys.argv) > 2 else 0.4
MSG = ("Here is a longer update so there is time to interrupt me. I measured the delays of each voice turn, "
       "compared the chimes with the pause detection, and checked how fast the speech server on the desktop answers. "
       "Most of the time goes into the chimes and the silence detection, while the server itself is quick.")
USER = "Wait, stop. I have a question about the chimes."

def simulated_user():
    pcm = np.frombuffer(httpx.post("http://tom:8000/v1/audio/speech", timeout=60, json={"model": "tts-1", "voice": "am_adam",
                        "response_format": "pcm", "input": USER}).content, dtype=np.int16).astype(np.float32) * gain
    while vb._active is None or vb._active.nref < 3.0 * 24000:
        time.sleep(0.02)
    t = time.perf_counter(); print(f"[test] simulated user starts talking ({len(pcm) / 24000:.1f}s)", flush=True)
    sd.play(pcm.astype(np.int16), 24000); sd.wait()     # callback stream: not tapped as reference
    print(f"[test] simulated user done after {time.perf_counter() - t:.1f}s", flush=True)

async def main():
    fn = getattr(cv.converse, "fn", cv.converse)
    if mode == "interrupt":
        threading.Thread(target=simulated_user, daemon=True).start()
    t0 = time.perf_counter()
    res = await fn(message=MSG, wait_for_response=True, metrics_level="verbose",
                   listen_duration_max=(6 if mode == "quiet" else 30))
    print(f"[test] converse returned after {time.perf_counter() - t0:.1f}s: {res!r}"[:500], flush=True)
    os._exit(0)

asyncio.run(main())
