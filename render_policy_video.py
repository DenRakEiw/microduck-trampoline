"""Replay a recorded policy rollout (record_rollout.py) in the full arena.

    python render_policy_video.py renders/land_rollout.npz --envs 25 5 9 --seconds 3.5 --cams hero side

The trained duck and the mat are set kinematically from the recording (the
training env has the same trampoline at the same place), the crowd and the
jury are animated around it. One mp4 per camera, episodes back to back.
"""
import argparse
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arena  # noqa: E402
import arena_crowd  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("npz")
ap.add_argument("--envs", type=int, nargs="+", default=[0])
ap.add_argument("--seconds", type=float, default=3.5)
ap.add_argument("--cams", nargs="+", default=["track", "hero"],
                help="arena camera names, or 'track' (free camera following the duck)")
ap.add_argument("--style", default="pastel", help="arena preset: pastel or gala")
ap.add_argument("--out", default=None, help="output prefix (default: npz name)")
ap.add_argument("--size", type=int, nargs=2, default=[1280, 720])
a = ap.parse_args()

rec = np.load(a.npz)
Q, names, adr, dt = rec["qpos"], list(rec["names"]), rec["adr"], float(rec["dt"])
model = arena.build_spec(style=a.style).compile()
data = arena.make_data(model)
anim = arena_crowd.CrowdAnimator(model)
trunk = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "trunk_base")

# recorded qpos slice -> arena qpos slice, matched by joint name
pairs = []
for n, src in zip(names, adr):
    short = n.split("/", 1)[1]
    short = "tramp_mat_z" if short == "mat_z" else short
    j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, short)
    if j < 0:
        raise SystemExit(f"joint {n} not in arena")
    w = {0: 7, 1: 4}.get(int(model.jnt_type[j]), 1)
    pairs.append((int(src), int(model.jnt_qposadr[j]), w))

W, H = a.size
r = mujoco.Renderer(model, H, W)
frames = {c: [] for c in a.cams}
fps = round(1.0 / dt)
n_steps = min(int(a.seconds / dt), Q.shape[0])
track = mujoco.MjvCamera()
track.type = mujoco.mjtCamera.mjCAMERA_FREE
track.azimuth, track.elevation, track.distance = 100.0, -12.0, 1.35
look = None
for e in a.envs:
    landed_at = None
    look = None
    for k in range(n_steps):
        q = Q[k, e]
        for src, dst, w in pairs:
            data.qpos[dst:dst + w] = q[src:src + w]
        mujoco.mj_kinematics(model, data)
        t = k * dt
        if landed_at is None and data.xpos[trunk][2] < arena.MAT_TOP + 0.16 and k > 3:
            landed_at = t
        excite = 0.3 if landed_at is None else 0.3 + 0.7 * min(1.0, (t - landed_at) / 0.4)
        anim.apply(data, t, excitement=excite, look_at=data.xpos[trunk].copy())
        mujoco.mj_forward(model, data)
        # tracking target: between mat centre and the duck, smoothed
        tgt = np.array([0.4 * data.xpos[trunk][0], 0.4 * data.xpos[trunk][1],
                        0.5 * (arena.MAT_TOP + 0.08) + 0.5 * data.xpos[trunk][2]])
        look = tgt if look is None else look + 0.15 * (tgt - look)
        track.lookat[:] = look
        for c in a.cams:
            r.update_scene(data, camera=track if c == "track" else c)
            r.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = True
            frames[c].append(r.render().copy())

import imageio.v2 as iio  # noqa: E402

prefix = a.out or os.path.splitext(a.npz)[0] + ("" if a.style == "pastel" else f"_{a.style}")
for c, fr in frames.items():
    p = f"{prefix}_{c}.mp4"
    iio.mimsave(p, fr, fps=fps, quality=8, macro_block_size=8)
    print("saved", p, len(fr), "frames")
