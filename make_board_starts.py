"""Library of "just left the diving board" states for the board fine-tune.

    python make_board_starts.py [--n 2400] [--out assets/board_starts.npz]

Each sample: the duck stands at the board tip in the full arena (STAND pose,
frozen joints), gets a push (vx forward, vz up: from a pure push like the old
physics demo, which tips the duck over the edge, to a small hop), and is
simulated passively on the CPU until it is clear of the board. The state at
that moment (robot qpos/qvel) and the pitch rotation so far are stored.
tramp_flip_board.py samples these at reset; the board itself does not exist
in the training env, which is fine because the duck has already left it.
"""
import argparse
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arena  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=2400)
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                              "assets", "board_starts.npz"))
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

rng = np.random.default_rng(a.seed)
m = arena.build_spec(style="pastel").compile()
board = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "board")
deck = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "tower_deck")
trunk = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "trunk_base")
nq_r, nv_r = 7 + 14, 6 + 14          # robot part of qpos/qvel (free joint + 14 servos)
names = [m.joint(i).name for i in range(15)]
assert names[0] == "trunk_base_freejoint" and m.jnt_qposadr[14] == 20
dt, sub = 0.02, round(0.02 / m.opt.timestep)

qs, vs, th0, meta = [], [], [], []
tries = 0
while len(qs) < a.n and tries < 4 * a.n:
    tries += 1
    hop = rng.random() < 0.7                       # 30 % pure push (tips over the edge)
    vx = rng.uniform(0.3, 0.85)
    vz = rng.uniform(0.2, 0.7) if hop else 0.0
    x0 = arena.BOARD_X1 - rng.uniform(0.01, 0.06)
    d = arena.make_data(m, x=x0)
    d.qvel[0], d.qvel[2] = vx, vz
    pitch = 0.0
    ok = False
    for k in range(60):                            # <= 1.2 s on the board
        for _ in range(sub):
            mujoco.mj_step(m, d)
            pitch += d.qvel[4] * m.opt.timestep     # body-frame omega_y (+ = forward)
        touching = any(c.geom1 in (board, deck) or c.geom2 in (board, deck) for c in d.contact[:d.ncon])
        if k > 2 and not touching and d.qpos[2] < arena.BOARD_TOP + 0.08:
            ok = True
            break
    if not ok:
        continue
    # rough landing point: free fall of the trunk down to ~mat height
    z_rel = d.qpos[2] - (arena.MAT_TOP + 0.12)
    t_fall = (d.qvel[2] + np.sqrt(d.qvel[2] ** 2 + 2 * 9.81 * max(z_rel, 0.0))) / 9.81
    x_land = d.qpos[0] + d.qvel[0] * t_fall
    if abs(x_land) > 0.28:
        continue
    qs.append(d.qpos[:nq_r].copy())
    vs.append(d.qvel[:nv_r].copy())
    th0.append(pitch)
    meta.append((vx, vz, x0, x_land))

qs, vs, th0, meta = map(np.asarray, (qs, vs, th0, meta))
os.makedirs(os.path.dirname(a.out), exist_ok=True)
np.savez_compressed(a.out, qpos=qs.astype(np.float32), qvel=vs.astype(np.float32),
                    theta0=th0.astype(np.float32), meta=meta.astype(np.float32), names=np.array(names))
print(f"saved {a.out}: {len(qs)} states from {tries} pushes")
print(f"  pitch at hand-off  : {np.degrees(th0).min():.0f} .. {np.degrees(th0).max():.0f} deg")
print(f"  pitch rate         : {vs[:, 4].min():.1f} .. {vs[:, 4].max():.1f} rad/s")
print(f"  trunk height       : {qs[:, 2].min():.3f} .. {qs[:, 2].max():.3f}")
print(f"  pure pushes (vz=0) : {(meta[:, 1] == 0).sum()}")
