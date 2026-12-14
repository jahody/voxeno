import sys, pathlib, numpy as np
from scipy.signal import resample_poly, butter, sosfilt
sys.path.insert(0, str(pathlib.Path(__file__).parent)); import voxeno_aec as va
sos = butter(4, [450, 4500], btype="band", fs=16000, output="sos")
for name in ["claude_only_a", "claude_only_b"]:
    z = np.load(pathlib.Path(__file__).parent / "results" / f"aec_{name}.npz")
    mic0 = resample_poly(z["mic"], 2, 3); ref0 = resample_poly(z["ref"], 2, 3); d = va.estimate_delay(mic0, ref0)
    mic = sosfilt(sos, mic0); ref = sosfilt(sos, ref0)
    for off_ms, P, mu in [(0, 10, 0.4), (-20, 10, 0.4), (-20, 10, 0.2), (-40, 12, 0.3)]:
        a = np.zeros_like(mic); s = d + int(off_ms * 16); m = min(len(ref), len(mic) - s); a[s:s + m] = ref[:m]
        aec = va.EchoCanceller(partitions=P, mu=mu); N = aec.N; res = np.zeros_like(mic)
        for i in range(0, len(mic) - N + 1, N):
            res[i:i + N], _ = aec.process(mic[i:i + N], a[i:i + N])
        q = slice(s + 3 * 16000, s + m)
        print(f"{name} band 450-4500 Hz, offset {off_ms:3d} ms, filter {P * 16} ms, mu {mu}: echo reduction {10 * np.log10(np.sum(mic[q] ** 2) / np.sum(res[q] ** 2)):5.1f} dB")
