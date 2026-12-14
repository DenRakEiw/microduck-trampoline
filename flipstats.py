"""Flip statistics from a record_rollout npz: total pitch rotation and the stand at the end.

    python flipstats.py renders/x.npz [--min-rot 330] [--quiet]

Rotation is the largest |pitch change| from the first frame (a duck that starts
turned around flips "negatively"). An episode counts when it rotated at least
--min-rot degrees, ends less than 30 deg tilted and was not cut short (the play
time-out at step 299 is not a crash). Board-library starts already carry up to
~110 deg of pitch, so use --min-rot 250 for them.

The summary also gives, over the successful episodes, the mean trunk tilt and
the RMS joint deviation from the HOME stand pose at the end ("how straight").
"""
import argparse
import numpy as np

HOME = dict(left_hip_yaw=0.0, left_hip_roll=-0.0873, left_hip_pitch=-0.4579, left_knee=-0.0049,
            left_ankle=0.4530, neck_pitch=0.3491, head_pitch=0.3491, head_yaw=0.0, head_roll=0.0,
            right_hip_yaw=0.0, right_hip_roll=0.0873, right_hip_pitch=0.4579, right_knee=0.0049,
            right_ankle=-0.4530)

ap = argparse.ArgumentParser()
ap.add_argument("npz")
ap.add_argument("--min-rot", type=float, default=330.0)
ap.add_argument("--quiet", action="store_true")
a = ap.parse_args()

d = np.load(a.npz)
Q, done, names, adr = d["qpos"], d["done"], list(d["names"]), d["adr"]
n0 = int(d["n_prefix"])
fi = [i for i, n in enumerate(names) if "free" in n]
o = adr[fi[0]]
qw, qx, qy, qz = (Q[..., o + 3 + k] for k in range(4))
ux = 2 * (qx * qz + qw * qy)
uz = 1 - 2 * (qx * qx + qy * qy)
th = np.degrees(np.unwrap(np.arctan2(ux, uz), axis=0))
T, E = th.shape
jcols = [(int(adr[i]), HOME[str(n).split("/")[-1]]) for i, n in enumerate(names)
         if str(n).split("/")[-1] in HOME]
res = []
for e in range(E):
    dd = np.where(done[n0:, e])[0]
    timeout = len(dd) > 0 and dd[0] >= 295
    crash = len(dd) > 0 and not timeout
    end = n0 + (dd[0] if len(dd) else T - n0) - 1
    tot = np.abs(th[:end + 1, e] - th[0, e]).max()
    tilt = np.degrees(np.arccos(np.clip(uz[end, e], -1, 1)))
    ok = tot >= a.min_rot and tilt < 30 and not crash
    dev = np.degrees(np.sqrt(np.mean([(Q[end, e, c] - h) ** 2 for c, h in jcols])))
    res.append((tot, tilt, crash, ok, dev))
r = np.array(res, float)
okm = r[:, 3] > 0
straight = (f"  ok_tilt {r[okm, 1].mean():.1f}  ok_jointdev {r[okm, 4].mean():.1f}" if okm.any() else "")
print(f"SUCCESS {int(okm.sum())}/{E}  rot_median {np.median(r[:, 0]):.0f}  crashes {int(r[:, 2].sum())}{straight}  ({a.npz})")
if not a.quiet:
    for e, (tot, tilt, crash, ok, dev) in enumerate(res):
        print(f"  env{e:2d}  rot {tot:5.0f}  tilt_end {tilt:4.0f}  jointdev {dev:4.0f}  {'CRASH' if crash else ''} {'OK' if ok else ''}")
