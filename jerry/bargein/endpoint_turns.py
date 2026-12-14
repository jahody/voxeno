"""Cut a recording of real speech into turns the way voxeno_fluid would: run its Endpointer in real time from a start
point, take the turn it returns, then go on from where that turn ended, until the recording runs out. Prints each
turn's span, how it ended, and the transcript. Used to check the end-of-turn rule on the user's real voice.
Usage: uvx --from voice-mode python -I -u endpoint_turns.py <wav> [start_s] [stop_s] [--end-ms=600]"""
import os, sys, time, wave, pathlib
import numpy as np
os.environ["VOXENO_FLUID"] = "0"; os.environ["VOXENO_BARGEIN"] = "0"
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import voxeno_fluid as vf

sys.stdout.reconfigure(errors="replace")
SR, FRAME = vf.SR, vf.FRAME


class ArraySource:
    def __init__(self, x):
        self.x, self.i, self.t0 = x, 0, time.perf_counter()
        self.speaking = False; self.dead = False

    def read(self, timeout):
        if self.i + FRAME > len(self.x):
            self.dead = True
            return None
        due = self.t0 + (self.i + FRAME) / SR
        while time.perf_counter() < due:
            time.sleep(0.002)
        f = self.x[self.i:self.i + FRAME]; self.i += FRAME
        return f.astype(np.int16)

    def close(self):
        pass


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    w = wave.open(args[0]); x = np.frombuffer(w.readframes(w.getnframes()), np.int16)
    if w.getframerate() != SR:
        from scipy.signal import resample_poly
        x = resample_poly(x.astype(np.float32), SR, w.getframerate()).astype(np.int16)
    pos = int(float(args[1]) * SR) if len(args) > 1 else 0
    stop = int(float(args[2]) * SR) if len(args) > 2 else len(x)
    end_ms = float(next((a.split("=")[1] for a in sys.argv if a.startswith("--end-ms=")), "600"))
    stt = vf._Stt()
    while pos < stop - SR:
        ep = vf.Endpointer(stt, 3, 300, end_ms, 2000, 0.5)
        src = ArraySource(x[pos:stop])
        audio, detected, spec = ep.run(src, 30.0)
        consumed = src.i
        how = next((d for t, e, d in reversed(ep.trace) if e in ("end", "stop")), "")
        if detected:
            t_speech = next((t for t, e, d in ep.trace if e == "speech"), 0.0)
            text = spec[0] if spec else stt.transcribe(audio)[0] + "  (transcribed after)"
            kind = "finished" if ep.finished else ("silence" if how.startswith("silence") else how.split(":")[0])
            print(f"  turn {(pos / SR) + t_speech:5.1f}-{(pos + consumed) / SR:5.1f}s ends by {kind:9} | {text}",
                  flush=True)
        pos += consumed


main()
