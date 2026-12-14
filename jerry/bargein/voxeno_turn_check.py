"""Check voxeno_turn against the reference code, and time both models on this machine.
- the numpy Whisper features against transformers.WhisperFeatureExtractor (needs transformers);
- Smart Turn's probability with either feature path;
- time per call for Silero VAD (32 ms window) and Smart Turn (8 s of audio).
Usage: uvx --with onnxruntime --with transformers --with scipy python -I -u voxeno_turn_check.py [wav ...]
(without a wav: a synthetic chirp plus noise)"""
import pathlib, sys, time, wave
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import voxeno_turn as vt


def load(path):
    w = wave.open(path); x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32)
    if w.getnchannels() > 1:
        x = x.reshape(-1, w.getnchannels()).mean(1)
    if w.getframerate() != 16000:
        from scipy.signal import resample_poly
        x = resample_poly(x, 16000, w.getframerate())
    return (x / 32768.0).astype(np.float32)


def main():
    clips = [(p, load(p)) for p in sys.argv[1:]]
    if not clips:
        t = np.arange(5 * 16000) / 16000
        rng = np.random.default_rng(0)
        clips = [("synthetic", (0.2 * np.sin(2 * np.pi * (200 + 300 * t) * t) + 0.01 * rng.normal(size=len(t)))
                  .astype(np.float32))]
    try:
        from transformers import WhisperFeatureExtractor
        fe = WhisperFeatureExtractor(chunk_length=8)
    except ImportError:
        fe = None
        print("transformers not installed: features not compared")
    st = vt.SmartTurn()
    for name, x in clips:
        mine = vt.whisper_features(x)
        line = f"{pathlib.Path(name).name}: {len(x) / 16000:.1f}s, Smart Turn p={st.probability(x):.4f}"
        if fe is not None:
            n = 8 * 16000
            a = x[-n:] if len(x) > n else np.pad(x, (n - len(x), 0))
            ref = fe(a, sampling_rate=16000, return_tensors="np", padding="max_length", max_length=n,
                     truncation=True, do_normalize=True).input_features.astype(np.float32)
            p_ref = float(np.asarray(st.sess.run(None, {"input_features": ref})[0]).reshape(-1)[0])
            line += f" | reference features p={p_ref:.4f}, max feature difference {np.abs(ref - mine).max():.2e}"
        print(line)
    x = clips[0][1]
    t0 = time.perf_counter()
    for _ in range(20):
        st.probability(x)
    print(f"Smart Turn: {(time.perf_counter() - t0) / 20 * 1000:.0f} ms per call (features + model)")
    vad = vt.SileroVad()
    probs = []
    t0 = time.perf_counter()
    for i in range(0, len(x) - 480, 480):
        probs += vad.feed(x[i:i + 480])
    dt = time.perf_counter() - t0
    print(f"Silero VAD: {dt / max(1, len(probs)) * 1000:.2f} ms per 32 ms window; "
          f"voice in {np.mean(np.array(probs) > 0.5) * 100:.0f}% of windows")


main()
