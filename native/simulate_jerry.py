"""Simulate JERRY's voice turns against TOM, using the OpenAI SDK the way VoiceMode 9.1 does.

Per turn: the PreToolUse hook calls the gate's /start, VoiceMode streams Claude's reply as TTS (pcm, model tts-1,
voice af_heart), then sends "your" recorded speech as mp3 to STT (model whisper-1, response_format text).
"Your" speech is made by Kokoro with another voice and padded with silence and a little noise, like a mic take.

Run with a venv that has openai, numpy and av:
  python simulate_jerry.py [--gate http://127.0.0.1:8001] [--api http://127.0.0.1:8000/v1]
"""

import argparse
import io
import json
import re
import time
import urllib.request

import av
import numpy as np
from openai import OpenAI

TURNS = [
    ("Sure. I read the gate script. Do you want me to run the tests now?", "Yes, please run the tests now."),
    ("All twenty two checks passed. Should I commit the change?", "Not yet. Show me the diff first."),
    ("Here is the diff. It touches two files, the server and the gate.", "Looks good. Go ahead and commit it."),
]


def words(s):
    return re.findall(r"[a-z0-9']+", s.lower())


def mic_take(client, text):
    """'Record' the user: Kokoro (am_adam) as wav, padded with 0.6 s of quiet noise each side, encoded as mp3."""
    wav = client.audio.speech.create(model="tts-1", voice="am_adam", input=text, response_format="wav").read()
    with av.open(io.BytesIO(wav)) as c:
        sr = c.streams.audio[0].rate
        pcm = np.concatenate([f.to_ndarray().reshape(-1) for f in c.decode(audio=0)]).astype(np.float32)
    if pcm.dtype != np.float32 or np.abs(pcm).max() > 1.5:
        pcm = pcm / 32768.0
    rng = np.random.default_rng(0)
    pad = (rng.standard_normal(int(0.6 * sr)) * 0.003).astype(np.float32)
    pcm = np.concatenate([pad, pcm, pad])
    s16 = (np.clip(pcm, -1, 1) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with av.open(buf, mode="w", format="mp3") as out:
        st = out.add_stream("libmp3lame", rate=sr, layout="mono")
        fr = av.AudioFrame.from_ndarray(s16.reshape(1, -1), format="s16", layout="mono")
        fr.sample_rate = sr
        for p in st.encode(fr):
            out.mux(p)
        for p in st.encode(None):
            out.mux(p)
    return buf.getvalue(), len(pcm) / sr


def hook(gate):
    t = time.perf_counter()
    with urllib.request.urlopen(gate + "/start", timeout=180) as r:
        body = json.loads(r.read())
    return time.perf_counter() - t, body


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", default="http://127.0.0.1:8001")
    ap.add_argument("--api", default="http://127.0.0.1:8000/v1")
    args = ap.parse_args()
    ok = True

    for i, (reply, said) in enumerate(TURNS, 1):
        dt, body = hook(args.gate)
        print(f"\nTurn {i}")
        print(f"  hook /start        {dt:6.2f} s   {body}")
        client = OpenAI(base_url=args.api, api_key="not-needed", max_retries=0, timeout=60)
        if i == 1:
            ids = [m.id for m in client.models.list().data]
            print(f"  models             {', '.join(ids)}")

        # Claude speaks: streamed pcm, as VoiceMode's TTS path does
        t = time.perf_counter()
        first = None
        audio = bytearray()
        with client.audio.speech.with_streaming_response.create(
                model="tts-1", voice="af_heart", input=reply, response_format="pcm") as resp:
            for chunk in resp.iter_bytes(4096):
                if first is None:
                    first = time.perf_counter() - t
                audio.extend(chunk)
        total = time.perf_counter() - t
        secs = len(audio) / 2 / 24000
        print(f"  TTS (Claude)       {total:6.2f} s   first bytes after {first:.2f} s, {secs:.1f} s of speech")
        ok &= secs > 1.0

        # You speak: mic take as mp3, transcribed as text (no language, as VoiceMode sends to tom:8000)
        mp3, take_s = mic_take(client, said)
        t = time.perf_counter()
        text = client.audio.transcriptions.create(model="whisper-1", file=("speech.mp3", mp3),
                                                  response_format="text")
        stt = time.perf_counter() - t
        text = text.strip() if isinstance(text, str) else str(text).strip()
        match = words(text) == words(said)
        ok &= match
        print(f"  STT (you)          {stt:6.2f} s   {take_s:.1f} s take -> {text!r} {'OK' if match else 'MISMATCH'}")

    # VoiceMode sends language="auto" to servers it treats as local (127.0.0.1, localhost)
    mp3, _ = mic_take(client, "Testing the automatic language setting.")
    text = client.audio.transcriptions.create(model="whisper-1", file=("speech.mp3", mp3),
                                              response_format="text", language="auto").strip()
    match = words(text) == words("Testing the automatic language setting.")
    ok &= match
    print(f"\nlanguage=auto       -> {text!r} {'OK' if match else 'MISMATCH'}")
    print("\nRESULT: " + ("all turns OK" if ok else "FAILED"))


if __name__ == "__main__":
    main()
