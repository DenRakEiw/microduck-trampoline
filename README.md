# Microduck Trampoline Arena 🦆🤸

A cute, slightly over-the-top 3D trampoline arena for the
[Microduck](https://github.com/pollen-robotics/microduck_rl) robot in MuJoCo, and
RL tasks (mjlab + rsl_rl PPO) that teach the duck to land on a bouncing mat,
flip on the rebound and stick the landing. Simulation only: a real Microduck
would not survive any of this.

*Ein Spaßprojekt: Sprungbrett → Trampolin → Salto, mit Microduck-Publikum und Reachy-Mini-Jury.*

![hero](docs/hero.jpg)

**Stage 1 trained:** the duck is dropped from up to 85 cm above the mat, lands,
rides out the bounce and stands (policy rollout replayed in the arena):

![landing](docs/landing.gif)

**Stage 2 trained:** the duck falls onto the mat, does a front flip on the
rebound and lands back on its feet (gala preset):

![flip](docs/flip_gala.gif)

**Stage 2b/2c trained:** the whole chain from the diving board: hop off the
board tip, land on the trampoline, front flip on the rebound, land on the feet:

![board flip](docs/board_flip_gala.gif)

**Standing up straight after the flip:** the flip net lands in a deep crouch
(trunk ~20° forward, neck folded down). 0.3 s after the landing it hands over
to the stage 1 landing net, which stands the duck up straight (trunk tilt
~2°), without losing a single flip:

![board flip stand](docs/board_flip_stand_gala.gif)

The trained flip net and landing net (ONNX and rsl_rl checkpoints) are on
Hugging Face: [DenRakEiw/microduck-trampoline](https://huggingface.co/DenRakEiw/microduck-trampoline).

| Microduck fans cheering (they clap with their feet) | Reachy Mini jury |
|---|---|
| ![crowd](docs/crowd.jpg) | ![jury](docs/jury.jpg) |

![board view](docs/board_pov.jpg)

### Second preset: `gala`

The same arena as an evening gala: dark ranks with scattered lights, four
lighting trusses with spotlights, a scoreboard, string lights, brass trim and a
golden duck trophy instead of rainbow, balloons and the giant rubber duck.
Physics and geometry are identical, only the look changes.

| `gala` | Jury in `gala` |
|---|---|
| ![gala](docs/hero_gala.jpg) | ![gala jury](docs/jury_gala.jpg) |

```python
spec = arena.build_spec(style="gala")   # or ARENA_STYLE=gala; default "pastel"
```

## The arena (`arena.py`, `arena_crowd.py`)

- Diving tower with a 52 cm board, 60 cm above the trampoline.
- Round trampoline (Ø 90 cm). The mat is a body on a vertical slide-joint
  spring: k = 600 N/m, c = 0.05 N·s/m, 0.10 kg, travel −20/+4 cm, stiff contact
  (`solref 0.004`) so the spring bounces instead of the soft contact eating the energy.
- 8 cm soft foam crash pads (`solref 0.05`): a 0.75 m drop sinks in ~4 cm.
- 24 Microduck fans in the stands: visual copies of the real robot model (mesh
  assets shared with the athlete), animated per frame: feet clapping, nodding,
  hopping.
- Jury of three Reachy Minis (official Pollen Robotics model, Apache-2.0) with
  "10" score cards; their heads follow the athlete, antennas wiggle.
- Only the board, tower deck, mat, pads and floor collide; everything else is
  decoration (`contype 0`).

Measured without a policy: tipping off the board tip at 0.5 m/s the duck lands
near the mat centre and rebounds ~48 cm (~0.6 s of air time); the mat travels
11.5 of its 20 cm.

## Training plan (back to front)

| Stage | Task | Status |
|---|---|---|
| 1 | `Mjlab-Tramp-Land-MicroDuck`: drop onto the bouncing mat (15 → 75 cm curriculum), land, settle, stand | trained (4000 iterations, 2 h 15 min on one RTX 5090); 31 of 32 play episodes stand for 8 s |
| 2 | `Mjlab-Tramp-Flip-MicroDuck`: front flip on the rebound, land back on the mat | trained (6000 iterations, 3 h 50 min); 29–32 of 32 play episodes flip and stand (checkpoints 3200–5999) |
| 2b | `Mjlab-Tramp-FlipBoard-MicroDuck`: the same flip, but starting right after leaving the diving board (push or small hop off the tip, 2400 precomputed states in `assets/board_starts.npz`), fine-tuned from the stage 2 checkpoint | trained (1500 iterations from model_5999): 44 of 128 board-library starts end in a flip and a stand (model_5999 alone: 0 of 64) |
| 2c | same task, 70 % board starts / 30 % mid-air starts, 3000 more iterations | trained; best model_9200: 46 of 128 board-library starts, 4 of 5 hops at 0.5 m/s take-off (5 of 5 flip, one lands badly); a further 2000 iterations (2d) brought nothing |
| 2e | `Mjlab-Tramp-FlipStand-MicroDuck`: penalties on joint deviation from HOME and trunk tilt, active only after the landing | ~1000 iterations from 2c model_9200: same flips, joint deviation 48° → 34°, still crouched |
| 2f | `Mjlab-Tramp-FlipStand2-MicroDuck`: the same penalties 3–4× stronger plus a head term | failed: reward hacking, the net finished the flip and then dropped onto the mat on purpose, because ending the episode cut off the penalties (0 of 64) |
| 2g | `Mjlab-Tramp-FlipStand3-MicroDuck`: positive, bounded bonuses (upright, pose, head) after the landing instead of penalties; NaN-safe observations | 2000 iterations from 2e model_10200: no more hacking, same flips, but still crouched (tilt 19°, joint deviation 35°, neck ~110° off HOME) |
| 2g + hand-off | flip net until 0.3 s after the landing, then the stage 1 landing net (`record_rollout.py --stand-policy`) | **works**: 26 of 64 mid-air starts and 4 of 5 board hops flip and end standing straight (tilt ~2°, joint deviation ~12°) |
| 3 | Dismount: flip off the trampoline onto the front crash pad, land on the feet and crouch | idea |
| 4 | Headstand at the board tip, tip off, half turn, feet-first onto the trampoline, flip, land | idea (passive probe: a headstand holds 0.5–0.8 s without control, so active balance looks plausible) |

Stage 2 details: rotation is integrated from the body pitch rate only while
airborne and roughly sagittal; progress pays increments of the rotation
frontier (a full flip pays the term weight once); landing terms only pay after
a completed flip (≥ 300°); a crash (touching the mat while not upright) ends the
episode. The actor gets a phase cue (remaining rotation, flip done) in the
otherwise unused `body_command` observation slots, so "standing before the flip"
and "standing after it" are distinguishable. Mid-flip airborne spawns (70 % → 30 %)
teach the landing first.

## Running

Needs an environment with `mjlab`, `mujoco`, `mujoco_warp`, `rsl_rl` and
`mjlab_microduck` (from [microduck_rl](https://github.com/pollen-robotics/microduck_rl))
installed; the robot XMLs are loaded from the installed package (override with
`MICRODUCK_XML_DIR`).

```bash
python view.py [gala]          # interactive viewer, duck at the board tip
python render_preview.py [gala]  # stills -> renders/
python render_drop_video.py    # passive drop video with cheering crowd
python physics_check.py        # bounce measurements

python smoke_tramp.py          # stage 1 env smoke test (GPU)
python train_tramp.py train Mjlab-Tramp-Land-MicroDuck --env.scene.num-envs 4096
python smoke_flip.py           # stage 2 env smoke test
python train_tramp.py train Mjlab-Tramp-Flip-MicroDuck --env.scene.num-envs 4096

# stage 2b: board starts, fine-tuned from the finished stage 2 run
python make_board_starts.py    # (re)builds assets/board_starts.npz, ~4 min CPU
python train_tramp.py train Mjlab-Tramp-FlipBoard-MicroDuck --env.scene.num-envs 4096 \
    --agent.resume True --agent.load-run '^<stage 2 run dir>$' --agent.load-checkpoint 'model_5999\.pt'

# policy video in the arena: roll out on the GPU env, replay with crowd + jury
python record_rollout.py Mjlab-Tramp-Land-MicroDuck path/to/model_3999.pt renders/land_rollout.npz
python render_policy_video.py renders/land_rollout.npz --envs 25 5 29 --seconds 3.2 --cams track hero [--style gala]

# start from the diving board instead: passive hop off the board tip in the
# arena (CPU), the trained policy takes over once the duck is clear of the board
python record_rollout.py Mjlab-Tramp-Flip-MicroDuck path/to/model.pt renders/flip_board.npz \
    --board 0.5 0.6 0.7 --board-vz 0.4 --steps 250
```

Standing up after the flip: hand over to the stage 1 landing net 0.3 s after
the landing (`--stand-policy-after`). The flip cue in actor observation slots
55–60 is zeroed for it, since stage 1 saw zeros there. A scripted stand-up
instead (`--stand-after`: blend chosen joints to the HOME pose) always tips
the duck forward; it needs its crouch for balance.

```
python record_rollout.py Mjlab-Tramp-FlipStand3-MicroDuck path/to/flip_model.pt renders/stand.npz \
    --board 0.4 0.5 0.6 0.7 0.8 --board-vz 0.5 --steps 300 \
    --stand-policy path/to/stage1/model_3999.pt --stand-policy-after 0.3
```

The board start is outside what stage 2 was trained on (it starts in the air
above the mat): at iteration 2200 only about one in ten hops from the board
ends in a flip and a clean stand. Stage 2b trains exactly these starts.

`flipstats.py renders/x.npz --min-rot 330` scores a recorded rollout: per env
the total pitch rotation, the tilt at the end, the RMS joint deviation from the
HOME pose and whether it crashed; a success
is a flip of at least `--min-rot` degrees that ends standing. For starts from
the board library use `--min-rot 250`, since those already carry up to ~110°
of pitch. Results of the 2b/2c run: hops with 0.5 m/s take-off work best
(4/5), 0.3 m/s gives 2/5, a passive roll off the tip (0 m/s) rotates ~340°
but never lands cleanly (0/5).

`train_tramp.py` registers the tasks and forwards to mjlab's `train` / `play`.
Logs go to `logs/rsl_rl/<experiment>/` (tensorboard).

## Credits and licences

- Microduck robot model and the base environment (rewards, DR, symmetry):
  [pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl), Apache-2.0.
  Not copied here; loaded from the installed package.
- Reachy Mini model: [pollen-robotics/reachy_mini](https://github.com/pollen-robotics/reachy_mini),
  Apache-2.0, converted meshes in `assets/reachy/` (see `NOTICE.md` there).
- [mjlab](https://github.com/mujocolab/mjlab), MuJoCo, MuJoCo Warp, rsl_rl.
- Inspired by HannesVonEssen's microduck-swing on Hugging Face.

This repository: Apache-2.0.
