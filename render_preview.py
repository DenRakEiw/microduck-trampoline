"""Rendert Vorschaubilder der Arena nach renders/."""
import math
import os
import sys

import mujoco
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arena  # noqa: E402
import arena_crowd  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "renders")
os.makedirs(OUT, exist_ok=True)

STYLE = sys.argv[1] if len(sys.argv) > 1 else "pastel"   # python render_preview.py gala
SUFFIX = "" if STYLE == "pastel" else f"_{STYLE}"
model = arena.build_spec(style=STYLE).compile()
print("nbody", model.nbody, "ngeom", model.ngeom, "nq", model.nq)
data = arena.make_data(model)
anim = arena_crowd.CrowdAnimator(model)
anim.apply(data, 0.37, excitement=0.9, look_at=[0.0, 0.0, 0.5])
mujoco.mj_forward(model, data)
r = mujoco.Renderer(model, 1080, 1920)
opt = mujoco.MjvOption()
r.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = True


def shot(name, cam):
    r.update_scene(data, camera=cam, scene_option=opt)
    r.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = True
    Image.fromarray(r.render()).save(os.path.join(OUT, f"{name}{SUFFIX}.png"))
    print("saved", name)


for cam in ("hero", "side", "board_pov", "low_wide", "jury", "crowd"):
    shot(cam, cam)

# Action-Shot: Ente hoch ueber dem Trampolin, halb im Salto
q, _ = arena.stand_pose()
data.qpos[0:3] = [0.02, 0.0, arena.MAT_TOP + 0.42]
ang = math.radians(-125)
data.qpos[3:7] = [math.cos(ang / 2), 0, math.sin(ang / 2), 0]
mujoco.mj_forward(model, data)
shot("action_hero", "hero")
shot("action_side", "side")
