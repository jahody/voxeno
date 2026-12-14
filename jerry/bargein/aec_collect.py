"""Collect echo-cancellation test data on JERRY: play 'Claude' speech (the reference) from the speakers, optionally
with a 'user' voice mixed in that is NOT in the reference (simulated double talk), while recording the mic the way
VoiceMode does (InputStream callback, 24 kHz, 30 ms blocks; playback by blocking OutputStream.write).
Saves results/aec_<name>.npz with mic, ref, user onset, and the perf_counter times of the first mic block and the
first playback write. Usage: python -u aec_collect.py"""
import pathlib, threading, time, queue, numpy as np, sounddevice as sd, httpx
SR = 24000
out = pathlib.Path(__file__).parent / "results"; out.mkdir(exist_ok=True)
def tts(text, voice):
    r = httpx.post("http://tom:8000/v1/audio/speech", timeout=60, json={"model": "tts-1", "voice": voice, "response_format": "pcm", "input": text})
    return np.frombuffer(r.content, dtype=np.int16).astype(np.float32)
claude_a = tts("Here is what I found. The recorder was waiting for a library to load, so it never heard you. "
               "I changed the start command so the library loads first, and now listening starts at once.", "af_heart")
claude_b = tts("Next, I measured the delays. Each turn has about five and a half seconds of fixed overhead, "
               "mostly the chimes and the pause detection, while the speech server itself is fast.", "af_heart")
user = tts("Wait, stop, I have a question about that.", "am_adam")
SCEN = [("claude_only_a", claude_a, None, 0), ("claude_only_b", claude_b, None, 0),
        ("user05_a", claude_a, 0.5, 4.0), ("user03_b", claude_b, 0.3, 4.0), ("user02_a", claude_a, 0.2, 6.0)]

for name, ref, ugain, onset in SCEN:
    mix = ref.copy()
    if ugain:
        i = int(onset * SR); seg = user * ugain
        mix[i:i + len(seg)] += seg[:len(mix) - i]
    q = queue.Queue(); first_mic = [None]
    def cb(indata, frames, t, status):
        if first_mic[0] is None: first_mic[0] = time.perf_counter()
        q.put(indata[:, 0].copy())
    t_play = [None]
    def player():
        time.sleep(0.5)
        with sd.OutputStream(samplerate=SR, channels=1, dtype="int16") as o:
            t_play[0] = time.perf_counter()
            for k in range(0, len(mix), 2048):          # VoiceMode-like chunked blocking writes
                o.write(np.clip(mix[k:k + 2048], -32768, 32767).astype(np.int16).reshape(-1, 1))
    with sd.InputStream(samplerate=SR, channels=1, dtype="int16", blocksize=720, callback=cb):
        th = threading.Thread(target=player); th.start(); th.join(); time.sleep(0.8)
    mic = np.concatenate(list(q.queue)).astype(np.float32)
    np.savez(out / f"aec_{name}.npz", mic=mic, ref=ref, user_onset=(onset if ugain else -1), ugain=(ugain or 0),
             t_first_mic=first_mic[0], t_play=t_play[0], user_len=len(user) / SR)
    print(f"{name:14}: mic {len(mic)/SR:5.1f}s peak {int(np.abs(mic).max()):5d} | ref {len(ref)/SR:4.1f}s | "
          f"playback started {t_play[0] - first_mic[0]:.3f}s after first mic block", flush=True)
    time.sleep(0.7)
