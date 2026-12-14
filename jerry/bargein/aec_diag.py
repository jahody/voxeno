"""Diagnose why the echo canceller does not converge on real data: coherence between mic and aligned reference,
and echo reduction for several alignments / filter lengths. Usage: python -u aec_diag.py [name]"""
import sys, pathlib, numpy as np
from scipy.signal import resample_poly, coherence
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import voxeno_aec as va
name = sys.argv[1] if len(sys.argv) > 1 else "claude_only_a"
z = np.load(pathlib.Path(__file__).parent / "results" / f"aec_{name}.npz")
mic = resample_poly(z["mic"], 2, 3); ref = resample_poly(z["ref"], 2, 3)
d = va.estimate_delay(mic, ref)
n = 1 << int(np.ceil(np.log2(len(mic) + len(ref))))
R = np.fft.rfft(mic, n) * np.conj(np.fft.rfft(ref, n)); cc = np.fft.irfft(R / (np.abs(R) + 1e-9), n)[:24000]
top = np.argsort(cc)[-5:][::-1]
print("GCC-PHAT top peaks (ms, value):", [(round(i / 16, 1), round(float(cc[i]), 3)) for i in top])
def aligned(off):
    a = np.zeros_like(mic); s = d + off; m = min(len(ref), len(mic) - s); a[s:s + m] = ref[:m]; return a, s, m
a, s, m = aligned(0)
f, C = coherence(mic[s:s + m], a[s:s + m], fs=16000, nperseg=1024)
bands = [(100, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 7000)]
print("coherence mic vs aligned ref:", ", ".join(f"{lo}-{hi} Hz {np.mean(C[(f >= lo) & (f < hi)]):.2f}" for lo, hi in bands))
lvl = np.sqrt(np.mean(mic[s:s + m] ** 2)) / np.sqrt(np.mean(a[s:s + m] ** 2))
print(f"echo level vs reference: {20 * np.log10(lvl):.1f} dB")
for off_ms, P, mu in [(0, 10, 0.4), (-30, 10, 0.4), (-80, 16, 0.4), (0, 20, 0.3), (-30, 20, 0.6)]:
    a, s, m = aligned(int(off_ms * 16))
    aec = va.EchoCanceller(partitions=P, mu=mu); N = aec.N; res = np.zeros_like(mic)
    for i in range(0, len(mic) - N + 1, N):
        res[i:i + N], _ = aec.process(mic[i:i + N], a[i:i + N])
    q = slice(s + 3 * 16000, s + m)
    print(f"offset {off_ms:4d} ms, filter {P * 16} ms, mu {mu}: echo reduction {10 * np.log10(np.sum(mic[q] ** 2) / np.sum(res[q] ** 2)):5.1f} dB")
