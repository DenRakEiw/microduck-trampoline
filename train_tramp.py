"""Launch mjlab train/play with the trampoline tasks registered.

    python train_tramp.py train Mjlab-Tramp-Land-MicroDuck --env.scene.num-envs 4096
    python train_tramp.py play  Mjlab-Tramp-Land-MicroDuck --checkpoint-file ...
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mjlab.tasks  # noqa: F401  (plugin loader: microduck tasks)
import tramp_task  # noqa: F401  (registers Mjlab-Tramp-Land-*)
import tramp_flip  # noqa: F401  (registers Mjlab-Tramp-Flip-*)
import tramp_flip_board  # noqa: F401  (registers Mjlab-Tramp-FlipBoard-*)
import tramp_flip_stand  # noqa: F401  (registers Mjlab-Tramp-FlipStand-*)

mode = sys.argv.pop(1)
if mode == "train":
    from mjlab.scripts.train import main
elif mode == "play":
    from mjlab.scripts.play import main
else:
    raise SystemExit(f"unknown mode {mode}")
sys.argv[0] = f"tramp-{mode}"
main()
