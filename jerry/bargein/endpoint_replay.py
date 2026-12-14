"""Replay the mic audio of a debug session (VOXENO_BARGEIN_DEBUG npz) from a given point through voxeno_fluid's
Endpointer, in real time and with the real speech server, and print its trace: what it heard, when it decided.
Usage: uvx --from voice-mode python -I -u endpoint_replay.py <npz> [start_seconds_at_mic | 'end'] [--end-ms=600]"""
import os, sys, time, pathlib
import numpy as np
os.environ["VOXENO_FLUID"] = "0"; os.environ["VOXENO_BARGEIN"] = "0"
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import voxeno_fluid as vf

SR, FRAME = vf.SR, vf.FRAME


class ArraySource:
    """Frames of a recording at real-time pace, as a live source would deliver them."""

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
    z = np.load(sys.argv[1])
    mic, ref, off = z["mic"], z["ref"], int(z["offset"])
    arg = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else "end"
    if arg == "end":
        start = (off + len(ref) + int(0.05 * SR)) if off > 0 else 0
    else:
        start = int(float(arg) * SR)
    end_ms = float(next((a.split("=")[1] for a in sys.argv if a.startswith("--end-ms=")), "600"))
    stt = vf._Stt()
    ep = vf.Endpointer(stt, 3, 300, end_ms, 2000, 2.0, spoken="I can do that now. It takes about a minute. Should I go ahead?")
    audio, detected, spec = ep.run(ArraySource(mic[start:]), 30.0)
    print(f"start {start / SR:.2f}s at the mic | detected {detected} | transcript {spec[0] if spec else None!r} | "
          f"{len(audio) / SR:.1f}s of audio")
    for t, e, d in ep.trace:
        print(f"  {t:6.2f} {e:7} {d}")


main()
