"""Physik-Check: Stehen auf dem Brett, Sturz vom Brett aufs Trampolin."""
import os, sys
import mujoco, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arena

m = arena.build_spec().compile()
jm = m.joint("tramp_mat_z"); qa = m.jnt_qposadr[jm.id]
mat_b = m.body("tramp_mat").id
board = {m.geom("board").id, m.geom("tower_deck").id}
mat_g = {m.geom("tramp_mat_col0").id, m.geom("tramp_mat_col1").id}

def contacts(d):
    s = set()
    for c in d.contact[:d.ncon]:
        for g in (c.geom1, c.geom2):
            if g in board: s.add("board")
            if g in mat_g: s.add("mat")
    return s

# (a) stehen
d = arena.make_data(m)
z0 = d.qpos[2]
for _ in range(int(2.0 / m.opt.timestep)): mujoco.mj_step(m, d)
print(f"(a) stehen 2 s: trunk z {z0:.3f} -> {d.qpos[2]:.3f}, x {d.qpos[0]:+.3f}, kontakte {contacts(d)}")

# (b) von der Brettspitze kippen (vx 0.3), Beine halten STAND
for vx in (0.3, 0.5):
    d = arena.make_data(m, x=arena.BOARD_X1 - 0.03)
    d.qvel[0] = vx
    zmin_mat, apex, events, prev = 0.0, [], [], set()
    air_top = -1
    for i in range(int(3.0 / m.opt.timestep)):
        mujoco.mj_step(m, d)
        c = contacts(d)
        zmin_mat = min(zmin_mat, d.qpos[qa])
        if "mat" in prev and "mat" not in c: air_top = d.qpos[2]
        if air_top > 0 and "mat" not in c: air_top = max(air_top, d.qpos[2])
        if "mat" in c and "mat" not in prev:
            events.append(f"t={d.time:.2f} Matte x={d.qpos[0]:+.2f}")
            if air_top > 0: apex.append(round(air_top - arena.MAT_TOP, 3)); air_top = -1
        if "board" in c and d.time > 0.3 and "board" not in prev: events.append(f"t={d.time:.2f} BRETT!")
        prev = c
    up = 1 - 2 * (d.qpos[4] ** 2 + d.qpos[5] ** 2)
    print(f"(b) vx={vx}: {events[:6]}  Rueckprall-Hoehen ueber Matte {apex[:4]}  "
          f"Matte tiefster Punkt {zmin_mat:.3f} (Anschlag {arena.MAT_TRAVEL[0]})  Ende z={d.qpos[2]:.2f} upright={up:.2f}")
