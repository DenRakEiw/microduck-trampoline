"""Arena interaktiv im MuJoCo-Viewer ansehen (Maus: drehen/zoomen, Strg+Rechtsklick: schubsen)."""
import os, sys
import mujoco, mujoco.viewer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arena
m = arena.build_spec(style=sys.argv[1] if len(sys.argv) > 1 else "pastel").compile()
d = arena.make_data(m, x=arena.BOARD_X1 - 0.03)
d.qvel[0] = 0.5
mujoco.viewer.launch(m, d)
