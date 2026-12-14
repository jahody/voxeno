"""Evaluate voxeno_aec on the recordings from aec_collect.py: echo reduction (ERLE) on Claude-only speech, false
triggers, and detection delay after the simulated user starts. Usage: python -u aec_eval.py [k_echo] [need] [vad]"""
import sys, glob, pathlib, numpy as np
from scipy.signal import resample_poly, butter, sosfilt
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from voxeno_aec import EchoCanceller, BargeInDetector, estimate_delay, FS
k_echo = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
need = int(sys.argv[2]) if len(sys.argv) > 2 else 6
vadl = int(sys.argv[3]) if len(sys.argv) > 3 else 2
for f in sorted(glob.glob(str(pathlib.Path(__file__).parent / "results" / "aec_*.npz"))):
    z = np.load(f)
    mic = resample_poly(z["mic"], 2, 3); ref = resample_poly(z["ref"], 2, 3)
    d = estimate_delay(mic, ref) - 320   # 20 ms causality margin
    sos = butter(4, [450, 4500], btype="band", fs=FS, output="sos"); mic = sosfilt(sos, mic); ref = sosfilt(sos, ref)
    refa = np.zeros_like(mic); n = min(len(ref), len(mic) - d); refa[d:d + n] = ref[:n]
    aec = EchoCanceller(partitions=10, mu=0.3); det = BargeInDetector(k_echo=k_echo, need=need, vad_level=vadl)
    N = aec.N; res = np.zeros_like(mic); est = np.zeros_like(mic)
    trig = None; speech_frames = 0
    onset = float(z["user_onset"]); user_mic_t = d / FS + onset if onset >= 0 else None
    for i in range(0, len(mic) - N + 1, N):
        e, y = aec.process(mic[i:i + N], refa[i:i + N], adapt=True)
        res[i:i + N] = e; est[i:i + N] = y
    for j in range(0, len(mic) - 480 + 1, 480):
        t = j / FS
        tr, sp = det.frame(res[j:j + 480], est[j:j + 480])
        if t < d / FS + 1.0:            # first second of playback: filter still converging, don't decide
            continue
        speech_frames += sp
        if tr and trig is None and t < d / FS + len(ref) / FS:
            trig = t
    # ERLE over Claude-only parts (exclude user segment)
    mask = np.zeros(len(mic), bool); mask[d + FS:d + n] = True
    if user_mic_t is not None:
        a = int(user_mic_t * FS); mask[a:a + int((float(z["user_len"]) + 0.5) * FS)] = False
    erle = 10 * np.log10(np.sum(mic[mask] ** 2) / (np.sum(res[mask] ** 2) + 1e-9))
    name = pathlib.Path(f).stem[4:]
    if user_mic_t is None:
        verdict = "FALSE TRIGGER at %.2fs" % trig if trig else "no trigger (correct)"
    else:
        verdict = (f"triggered {trig - user_mic_t:+.2f}s after user started" if trig and trig >= user_mic_t - 0.1
                   else f"FALSE TRIGGER before user ({trig:.2f}s)" if trig else "MISSED the user")
    print(f"{name:14} delay {d / FS * 1000:4.0f} ms | echo reduction {erle:5.1f} dB | {verdict}", flush=True)
