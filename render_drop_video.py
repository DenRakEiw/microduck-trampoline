"""Kurzes Vorschauvideo: Ente (ohne Policy, Beine in STAND) kippt von der
Brettspitze aufs Trampolin. Zeigt nur Szene + Physik, noch kein Training."""
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arena  # noqa: E402
import arena_crowd  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "renders")
FPS = 30
W, H = 1280, 720

model = arena.build_spec().compile()
data = arena.make_data(model, x=arena.BOARD_X1 - 0.03)
data.qvel[0] = 0.5
anim = arena_crowd.CrowdAnimator(model)
trunk = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "trunk_base")
r = mujoco.Renderer(model, H, W)

frames = {"side": [], "hero": []}
steps_per_frame = int(round(1.0 / FPS / model.opt.timestep))
for f in range(int(3.2 * FPS)):
    for _ in range(steps_per_frame):
        mujoco.mj_step(model, data)
    t = data.time
    excite = 0.25 + 0.75 * min(1.0, max(0.0, (t - 0.45) / 0.3))  # Jubel ab der Landung
    anim.apply(data, t, excitement=excite, look_at=data.xpos[trunk].copy())
    mujoco.mj_forward(model, data)
    for cam in frames:
        r.update_scene(data, camera=cam)
        r.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = True
        frames[cam].append(r.render().copy())

try:
    import imageio.v2 as iio
    for cam, fr in frames.items():
        p = os.path.join(OUT, f"drop_{cam}.mp4")
        iio.mimsave(p, fr, fps=FPS, quality=8, macro_block_size=8)
        print("saved", p)
except Exception as e:  # kein ffmpeg -> GIF
    print("mp4 failed:", e)
    from PIL import Image
    for cam, fr in frames.items():
        ims = [Image.fromarray(x).resize((640, 360)) for x in fr]
        p = os.path.join(OUT, f"drop_{cam}.gif")
        ims[0].save(p, save_all=True, append_images=ims[1:], duration=int(1000 / FPS), loop=0)
        print("saved", p)
