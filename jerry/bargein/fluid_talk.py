"""Live conversation test with a person, on JERRY's speakers and mic, in VoiceMode's real converse code with the
add-ons (loaded from this folder). A fixed script of turns; prints what was heard and, per turn, how long after the
person's last sound the turn ended and how soon Claude's next reply started. Stops if nobody answers the first turn.
Usage: uvx --from voice-mode python -I -u fluid_talk.py"""
import asyncio, os, pathlib, sys, time
sys.stdout.reconfigure(errors="replace")
HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))
from scipy import signal  # noqa: F401
import httpx
import voxeno_fluid as vf
import voxeno_bargein as vb
from voice_mode.tools import converse as cv

TURNS = [
    ("Hi, this is the live test of the new voice mode. Can you hear me? Just answer normally.", True),
    ("Great. Answer this one right away, without waiting: what did you have for breakfast, or what will you have?", True),
    ("Now say a sentence with a pause in the middle, as if you are thinking about how to finish it.", True),
    ("Next: say something short, like sounds good, then wait about a second, and add something more.", True),
    ("Got it, I will look into that.", True),
    ("Now I will talk for a while, and you can interrupt me whenever you like, just start speaking. I measured the "
     "delays of each voice turn, compared the chimes with the pause detection, and checked how fast the speech "
     "server on the desktop answers. Most of the time used to go into the chimes and the silence detection, while "
     "the server itself is quick. Now the turn ends when your sentence is finished, and the reply starts sooner.", True),
    ("Last question: how did that feel compared to before? Anything that felt slow or cut you off?", True),
    ("Thanks, that is the end of the test.", False),
]


async def main():
    httpx.get("http://tom:8001/start", timeout=150)
    fn = getattr(cv.converse, "fn", cv.converse)
    t_prev_end = None
    for i, (msg, wait) in enumerate(TURNS):
        t_call = time.perf_counter()
        res = await fn(message=msg, wait_for_response=wait, metrics_level="summary")
        t_ret = time.perf_counter()
        ep = vf.last
        gap = ""
        if wait and ep is not None and ep.t0 and ep.t0 > t_call and ep.last_voice is not None:
            gap = f" | turn ended {ep.t_end - ep.last_voice:.2f}s after your last sound"
            how = next((d for t, e, d in reversed(ep.trace) if e == "end"), "")
            gap += f" ({how.split(':')[0] or 'no end decision'})"
        cut = " | you interrupted" if "interrupted" in res else ""
        print(f"turn {i + 1}: {res.split('| Timing')[0].strip()[:160]}{gap}{cut}", flush=True)
        if i == 0 and "No speech" in res:
            print("nobody answered: stopping", flush=True)
            break
        await asyncio.sleep(1.5 if i != 3 else 2.5)     # Claude "thinking"
    os._exit(0)


asyncio.run(main())
