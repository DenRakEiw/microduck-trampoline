"""Run a trained policy in the (GPU) training env and save joint trajectories.

    python record_rollout.py Mjlab-Tramp-Land-MicroDuck path/to/model.pt out.npz [--envs 32] [--steps 400]

Saves per env: qpos of the robot (by joint name), the mat slide, done flags.
`render_policy_video.py` replays them kinematically in the full arena.

--board VX [VX ...]: start like the old physics demo instead of the task's own
reset: the duck stands at the board tip with frozen joints, gets a push of VX
m/s and tips off passively (CPU MuJoCo, full arena incl. board). As soon as it
is clear of the board the state is copied into the training env (one env per
VX) and the policy takes over. The passive part is prepended to the recording.
"""
import argparse
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mjlab.tasks  # noqa: F401
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

import tramp_flip  # noqa: F401
import tramp_flip_board  # noqa: F401
import tramp_task  # noqa: F401

def board_start(env, venv, names, adr, speeds, hold, dt, handoff="clear", x0=None, vz=0.0):
    """Passive tip-off in the arena (CPU), then copy the state into the GPU env."""
    import mujoco
    import arena
    am = arena.build_spec(style="pastel").compile()
    board = mujoco.mj_name2id(am, mujoco.mjtObj.mjOBJ_GEOM, "board")
    deck = mujoco.mj_name2id(am, mujoco.mjtObj.mjOBJ_GEOM, "tower_deck")
    m = env.sim.mj_model
    # training joint -> arena joint (qpos adr, dof adr, widths)
    maps = []
    for i, n in enumerate(names):
        short = n.split("/", 1)[1]
        short = "tramp_mat_z" if short == "mat_z" else short
        j = mujoco.mj_name2id(am, mujoco.mjtObj.mjOBJ_JOINT, short)
        nq, nv = {0: (7, 6), 1: (4, 3)}.get(int(am.jnt_type[j]), (1, 1))
        maps.append((int(adr[i]), int(m.jnt_dofadr[i]), int(am.jnt_qposadr[j]), int(am.jnt_dofadr[j]), nq, nv))
    sub = round(dt / am.opt.timestep)
    hold_n = round(hold / dt)
    trajs, states = [], []
    for vx in speeds:
        d = arena.make_data(am, x=arena.BOARD_X1 - 0.03 if x0 is None else x0)
        d.qvel[0] = vx
        d.qvel[2] = vz   # small hop: feet leave the board at once, no tipping torque
        frames = []
        for k in range(200):
            frames.append(d.qpos.copy())
            for _ in range(sub):
                mujoco.mj_step(am, d)
            touching = any(c.geom1 in (board, deck) or c.geom2 in (board, deck) for c in d.contact[:d.ncon])
            if handoff == "edge" and d.qpos[0] > arena.BOARD_X1:
                break   # trunk over the tip: policy takes over, feet still at the edge
            if k > 2 and not touching and d.qpos[2] < arena.BOARD_TOP + 0.08:
                break
        trajs.append(frames)
        states.append((d.qpos.copy(), d.qvel.copy()))
        print(f"vx {vx:.2f}: clear of the board after {len(frames) * dt:.2f} s, "
              f"trunk z {d.qpos[2]:.3f}, pitch rate {d.qvel[4]:.2f} rad/s")
    L = max(len(t) for t in trajs) + hold_n
    nq_train = m.nq
    prefix = np.zeros((L, len(speeds), nq_train), np.float32)
    for e, fr in enumerate(trajs):
        fr = [fr[0]] * (L - len(fr)) + fr          # stand still at the tip first
        for k, q in enumerate(fr):
            for sq, sv, aq, av, nq, nv in maps:
                prefix[k, e, sq:sq + nq] = q[aq:aq + nq]
    qpos = env.sim.data.qpos
    qvel = env.sim.data.qvel
    for e, (q, v) in enumerate(states):
        for sq, sv, aq, av, nq, nv in maps:
            qpos[e, sq:sq + nq] = torch.as_tensor(q[aq:aq + nq], dtype=qpos.dtype, device=qpos.device)
            qvel[e, sv:sv + nv] = torch.as_tensor(v[av:av + nv], dtype=qvel.dtype, device=qvel.device)
    env.sim.forward()
    return prefix, venv.get_observations()


ap = argparse.ArgumentParser()
ap.add_argument("task")
ap.add_argument("checkpoint")
ap.add_argument("out")
ap.add_argument("--envs", type=int, default=32)
ap.add_argument("--steps", type=int, default=400)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--board", type=float, nargs="*", default=None, help="push speeds for the board start")
ap.add_argument("--handoff", choices=["clear", "edge"], default="clear",
                help="clear: once free of the board; edge: once the trunk is over the tip")
ap.add_argument("--board-vz", type=float, default=0.0, help="upward speed of the push (hop)")
ap.add_argument("--keep-off-mat", action="store_true",
                help="board start: keep the training's 40 cm off-mat termination (default: off for the video)")
ap.add_argument("--board-x", type=float, default=None, help="start x (default: 3 cm behind the tip)")
ap.add_argument("--hold", type=float, default=0.6, help="seconds standing at the board tip before the push")
a = ap.parse_args()

torch.manual_seed(a.seed)
env_cfg = load_env_cfg(a.task, play=True)
env_cfg.scene.num_envs = len(a.board) if a.board else a.envs
env_cfg.seed = a.seed
if a.board and not a.keep_off_mat:
    env_cfg.terminations.pop("tramp_off_mat", None)   # video: the visible mat is 45 cm
agent_cfg = load_rl_cfg(a.task)
env = ManagerBasedRlEnv(cfg=env_cfg, device="cuda:0")
venv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
runner = (load_runner_cls(a.task) or MjlabOnPolicyRunner)(venv, asdict(agent_cfg), device="cuda:0")
runner.load(a.checkpoint, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
policy = runner.get_inference_policy(device="cuda:0")

m = env.sim.mj_model
names = [m.joint(i).name for i in range(m.njnt)]
adr = [int(m.jnt_qposadr[i]) for i in range(m.njnt)]
obs = venv.get_observations()
prefix = None
if a.board:
    prefix, obs = board_start(env, venv, names, adr, a.board, a.hold, env.step_dt, a.handoff, a.board_x, a.board_vz)
qs, dones = [], []
with torch.inference_mode():
    for _ in range(a.steps):
        qs.append(env.sim.data.qpos.detach().cpu().numpy().copy())
        obs, _, d, _ = venv.step(policy(obs))
        dones.append(d.detach().cpu().numpy().copy())
Q = np.stack(qs)
if prefix is not None:
    Q = np.concatenate([prefix, Q], 0)
    print("board start: passive frames", prefix.shape[0])
np.savez_compressed(a.out, qpos=Q, n_prefix=0 if prefix is None else prefix.shape[0], done=np.concatenate([np.zeros((Q.shape[0] - len(dones), Q.shape[1]), bool), np.stack(dones)], 0), names=np.array(names),
                    adr=np.array(adr), dt=env.step_dt)
print("saved", a.out, Q.shape, "joints:", names[:4], "...")
