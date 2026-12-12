"""Trampoline Stage 2b: the Stage-2 flip, but starting from the diving board.

Registers ``Mjlab-Tramp-FlipBoard-MicroDuck``: same env, rewards and
observations as ``Mjlab-Tramp-Flip-MicroDuck`` (so the Stage-2 checkpoint
loads as is), only the reset changes. A share of the episodes starts from a
state sampled from assets/board_starts.npz (make_board_starts.py): the duck
has just left the board after a push or a small hop, possibly already
rotating forward (up to ~110 deg, 8 rad/s for pure pushes). The rest keeps
the Stage-2 starts so the old skill is not forgotten.

The pitch rotation the duck already made on the board edge is preset into
the flip counter, so going all the way round from a tipping start counts as
the flip too (a salto straight off the board).

Fine-tune from the finished Stage-2 run (same experiment folder):
    python train_tramp.py train Mjlab-Tramp-FlipBoard-MicroDuck --env.scene.num-envs 4096 \
        --agent.resume True --agent.load-run '^<stage-2 run dir>$' --agent.load-checkpoint 'model_5999\\.pt'
"""

from __future__ import annotations

import math
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import EventTermCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab_microduck.tasks import MicroduckOnPolicyRunner
from mjlab_microduck.tasks import mdp as microduck_mdp

import tramp_flip as F

TASK_ID = "Mjlab-Tramp-FlipBoard-MicroDuck"
LIBRARY = Path(__file__).resolve().parent / "assets" / "board_starts.npz"


def _board_library(env: ManagerBasedRlEnv):
    """Load the state library once, as tensors in the training env's joint order."""
    if getattr(env, "_board_lib", None) is not None:
        return env._board_lib
    lib = np.load(LIBRARY)
    names = [str(n) for n in lib["names"]]
    m = env.sim.mj_model
    robot = env.scene["robot"]
    qcols, vcols = [], []
    for n in names:
        j = m.joint("robot/" + n).id
        width_q, width_v = (7, 6) if n.endswith("freejoint") else (1, 1)
        qcols += list(range(int(m.jnt_qposadr[j]), int(m.jnt_qposadr[j]) + width_q))
        vcols += list(range(int(m.jnt_dofadr[j]), int(m.jnt_dofadr[j]) + width_v))
    assert qcols[:7] == list(range(7)), "robot free joint expected at qpos[0:7]"
    dev = env.device
    env._board_lib = dict(
        qpos=torch.as_tensor(lib["qpos"], device=dev),
        qvel=torch.as_tensor(lib["qvel"], device=dev),
        theta0=torch.as_tensor(lib["theta0"], device=dev),
        qcols=torch.as_tensor(qcols, device=dev),
        vcols=torch.as_tensor(vcols, device=dev),
        servo_q=torch.as_tensor([7 + i for i in microduck_mdp._servo_joint_ids(env, robot)], device=dev),
    )
    return env._board_lib


def _quat_mul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz,
                        aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw], -1)


def reset_flip_board(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    board_prob: float = 0.5,
    midflip_prob: float = 0.15,
    yaw_noise: float = math.radians(10.0),
    xy_noise: float = 0.02,
    joint_noise: float = 0.05,
    vel_noise: float = 0.1,
    **flip_kwargs,
):
    """Stage-2 reset for everyone, then overwrite a slice with board-departure states."""
    if env_ids is None or len(env_ids) == 0:
        return
    dev = env.device
    env_ids = env_ids.to(dev, dtype=torch.long)
    F.reset_flip(env, env_ids, midflip_prob=midflip_prob, **flip_kwargs)
    ids = env_ids[torch.rand(len(env_ids), device=dev) < board_prob]
    n = len(ids)
    if n == 0:
        return
    lib = _board_library(env)
    pick = torch.randint(0, lib["qpos"].shape[0], (n,), device=dev)
    q = lib["qpos"][pick].clone()
    v = lib["qvel"][pick].clone()

    # small yaw about the mat centre (the actor sees no position), xy jitter
    yaw = (torch.rand(n, device=dev) * 2 - 1) * yaw_noise
    c, s = torch.cos(yaw), torch.sin(yaw)
    x, y = q[:, 0].clone(), q[:, 1].clone()
    q[:, 0] = c * x - s * y + (torch.rand(n, device=dev) * 2 - 1) * xy_noise
    q[:, 1] = s * x + c * y + (torch.rand(n, device=dev) * 2 - 1) * xy_noise
    vx, vy = v[:, 0].clone(), v[:, 1].clone()
    v[:, 0] = c * vx - s * vy
    v[:, 1] = s * vx + c * vy
    qyaw = torch.stack([torch.cos(yaw / 2), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2)], -1)
    q[:, 3:7] = _quat_mul(qyaw, q[:, 3:7])
    v[:, 0:3] += (torch.rand(n, 3, device=dev) * 2 - 1) * vel_noise

    d = env.sim.data
    rows = ids[:, None]
    d.qpos[rows, lib["qcols"][None, :]] = q
    d.qvel[rows, lib["vcols"][None, :]] = v
    sq = lib["servo_q"]
    d.qpos[rows, sq[None, :]] += (torch.rand(n, len(sq), device=dev) * 2 - 1) * joint_noise

    th = lib["theta0"][pick]
    env._flip_accum[ids] = th
    env._flip_max[ids] = th
    env._flip_paid[ids] = th
    env._flip_landed[ids] = False
    env._flip_bonus_paid[ids] = False


def make_tramp_flip_board_env_cfg(play: bool = False):
    cfg = F.make_tramp_flip_env_cfg(play=play)
    old = cfg.events.pop("reset_flip")
    params = {k: v for k, v in old.params.items() if k != "midflip_prob"}
    params.update(board_prob=1.0 if play else 0.5, midflip_prob=0.0 if play else 0.15)
    cfg.events["reset_flip_board"] = EventTermCfg(func=reset_flip_board, mode="reset", params=params)
    cfg.curriculum.pop("midflip_mix", None)   # fixed mix; the step counter restarts on resume
    return cfg


TrampFlipBoardRlCfg = deepcopy(F.TrampFlipRlCfg)
TrampFlipBoardRlCfg.experiment_name = "microduck_tramp_flip"   # resume from the Stage-2 run dir
TrampFlipBoardRlCfg.run_name = "tramp_flip_board"
TrampFlipBoardRlCfg.max_iterations = 1500

register_mjlab_task(
    task_id=TASK_ID,
    env_cfg=make_tramp_flip_board_env_cfg(),
    play_env_cfg=make_tramp_flip_board_env_cfg(play=True),
    rl_cfg=TrampFlipBoardRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
