import sys, glob, numpy as np
f = sorted(glob.glob(sys.argv[1] + "/bargein_*.npz"))[-1]; z = np.load(f); F = z["frames"]
print("file", f.split("\\")[-1].split("/")[-1], "| frames", len(F), "| offset", int(z["offset"]), "| trigger index", int(z["trigger"]))
print(" played  erle    resid     echo   noise vad speech hit aligned")
for row in F[::5]:
    t, erle, er, yr, nz, v, sp, hit, al = row
    print(f"{t:6.2f} {erle:5.1f} {er:8.0f} {yr:8.0f} {nz:7.0f}  {int(v)}    {int(sp)}     {int(hit)}   {int(al)}")
