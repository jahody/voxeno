"""Learn the user's voice for voxeno_speaker: asks them to talk, records, and stores the profile (256 numbers).

    uvx --with onnxruntime --from voice-mode==9.1.0 python -I -u voxeno_enroll.py [--seconds 30] [--delay 0] [--keep x.wav]

The recording is thrown away unless --keep names a file. Run it when no listener of VoiceMode is open (120 s after the
last voice turn; --delay waits), because that one would answer "Okay." into the recording.
"""
import argparse, os, pathlib, sys, time, wave

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import httpx
import numpy as np
import sounddevice as sd

import voxeno_speaker as vs
import voxeno_turn as vt

SR = 24000


def say(text):
    r = httpx.post("http://tom:8000/v1/audio/speech", timeout=60,
                   json={"model": "tts-1", "voice": "af_heart", "input": text, "response_format": "pcm"})
    r.raise_for_status()
    sd.play(np.frombuffer(r.content, np.int16), SR, blocking=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--delay", type=float, default=0)
    ap.add_argument("--keep")
    a = ap.parse_args()
    time.sleep(a.delay)
    httpx.get("http://tom:8001/start", timeout=150)
    say(f"Please talk for {a.seconds:.0f} seconds after the beep, in English, about anything you like. "
        "Only you, please.")
    time.sleep(0.3)
    sd.play((8000 * np.sin(2 * np.pi * 880 * np.arange(int(0.2 * SR)) / SR)).astype(np.int16), SR, blocking=True)
    time.sleep(0.3)
    audio = sd.rec(int(a.seconds * SR), samplerate=SR, channels=1, dtype="int16", blocking=True)[:, 0]
    if a.keep:
        with wave.open(a.keep, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(audio.tobytes())
    v = vs.voiced(vt.to16k(audio))
    n = 3 * vs.SR16
    parts = [vs.embed(v[i:i + n]) for i in range(0, len(v) - n + 1, n)]
    print(f"{len(v) / vs.SR16:.1f} s of speech in {a.seconds:.0f} s")
    if len(parts) < 4:
        say("I didn't hear enough speech. Let's try that again later.")
        print("FAILED: at least 12 s of speech needed; no profile stored"); return 1
    rest = [float(p @ (m / np.linalg.norm(m))) for i, p in enumerate(parts)
            for m in [np.sum([q for j, q in enumerate(parts) if j != i], axis=0)]]
    print("each 3 s against the others:", " ".join(f"{x:.2f}" for x in rest))
    m = np.sum(parts, axis=0)
    os.makedirs(os.path.dirname(vs.PROFILE), exist_ok=True)
    np.save(vs.PROFILE, (m / np.linalg.norm(m)).astype(np.float32))
    print("stored", vs.PROFILE)
    say("Thank you, I've got it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
