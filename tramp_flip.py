"""Trampoline Stage 2: front flip on the rebound, land back on the mat, settle.

Registers ``Mjlab-Tramp-Flip-MicroDuck`` on top of the Stage-1 env
(tramp_task.make_tramp_land_env_cfg): same trampoline entity, same DR/obs,
same landing terms, but the landing terms only pay AFTER a completed flip.

Flip accounting (per env, step-guarded):
  accum += omega_y(body) * dt   only while airborne (no robot-mat contact)
                                 and roughly sagittal (side twists don't count)
  progress pays increments of min(max(accum), 2 pi): a full flip = weight.
  completed = max(accum) >= FLIP_DONE (300 deg).
Forward = +omega_y in the body frame (roulade convention, verified there).

Phase cue (sim-only show, so the unused body_command slots carry it):
  body_command[0] = remaining rotation fraction 1 - clamp(max/2pi)
  body_command[2] = completed flag
Without it "standing before the flip" and "standing after the flip" are the
same observation and the actor cannot tell whether to flip or to settle.
The chained runner later computes the same cue from the IMU.

Spawns: board-like drops (must flip on the rebound) + mid-flip airborne
spawns (reverse curriculum: teaches the landing from iteration 0).
"""

from __future__ import annotations

import math
import sys
from copy import deepcopy
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.registry import register_mjlab_task

from mjlab_microduck.tasks import MicroduckOnPolicyRunner
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_roulade_env_cfg import TUCK_OVERRIDES

import tramp_task as T

TASK_ID = "Mjlab-Tramp-Flip-MicroDuck"
TWO_PI = 2.0 * math.pi
FLIP_DONE = math.radians(300.0)
EPISODE_LENGTH_S = 4.0
_FLAT_FULL, _FLAT_ZERO = 0.5, 0.866


# ── Flip state ───────────────────────────────────────────────────────────────

def _flip_state(env: ManagerBasedRlEnv):
    if not hasattr(env, "_flip_accum"):
        z = torch.zeros(env.num_envs, device=env.device)
        env._flip_accum = z.clone()
        env._flip_max = z.clone()
        env._flip_paid = z.clone()
        env._flip_landed = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        env._flip_bonus_paid = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        env._flip_last_step = -1
    return env


def _any_contact(env, name):
    found = env.scene.sensors[name].data.found
    return (found.view(found.shape[0], -1) > 0).any(dim=-1)


def _update_flip(env: ManagerBasedRlEnv) -> None:
    _flip_state(env)
    step = int(env.common_step_counter)
    if step == env._flip_last_step:
        return
    robot = env.scene["robot"]
    omega = torch.nan_to_num(robot.data.root_link_ang_vel_b[:, 1], nan=0.0)
    airborne = ~_any_contact(env, "robot_mat_contact")
    q = robot.data.root_link_quat_w
    lat_z = (2.0 * (q[:, 2] * q[:, 3] + q[:, 0] * q[:, 1])).abs()
    t = torch.clamp((_FLAT_ZERO - lat_z) / (_FLAT_ZERO - _FLAT_FULL), 0.0, 1.0)
    flat = t * t * (3.0 - 2.0 * t)
    env._flip_accum += omega * env.step_dt * airborne.float() * flat
    env._flip_max = torch.maximum(env._flip_max, env._flip_accum)
    done = env._flip_max >= FLIP_DONE
    feet = _any_contact(env, "feet_ground_contact")
    upright = T._upright(env)
    env._flip_landed |= done & feet & (upright > 0.8)
    env._flip_last_step = step


def _completed(env) -> torch.Tensor:
    _update_flip(env)
    return env._flip_max >= FLIP_DONE


# ── Rewards ──────────────────────────────────────────────────────────────────

def flip_progress(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Pays increments of the rotation frontier; a full flip totals weight x 1."""
    _update_flip(env)
    front = torch.clamp(env._flip_max, max=TWO_PI)
    delta = torch.clamp(front - env._flip_paid, min=0.0)
    env._flip_paid = torch.maximum(env._flip_paid, front)
    return delta / (env.step_dt * TWO_PI)


def flip_landing_bonus(env: ManagerBasedRlEnv) -> torch.Tensor:
    """One-shot on the first step with feet on the mat, upright, after a completed flip."""
    _update_flip(env)
    fire = env._flip_landed & ~env._flip_bonus_paid
    env._flip_bonus_paid |= fire
    return fire.float() / env.step_dt


def _gated(fn):
    def g(env: ManagerBasedRlEnv, **kw) -> torch.Tensor:
        return fn(env, **kw) * _completed(env).float()
    g.__name__ = "after_flip_" + fn.__name__
    return g


after_flip_stand = _gated(T.tramp_stand)
after_flip_settle = _gated(T.tramp_settle)
after_flip_upright = _gated(T.tramp_upright)
after_flip_pose = _gated(T.tramp_pose)


def flip_sideways_rate(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Roll + yaw rate^2 (body frame): a flip is sagittal."""
    w = env.scene["robot"].data.root_link_ang_vel_b
    return w[:, 0] ** 2 + w[:, 2] ** 2


# ── Terminations ─────────────────────────────────────────────────────────────

def flip_crash(env: ManagerBasedRlEnv, max_tilt: float = math.radians(60.0), min_height: float = 0.05):
    """Touching the mat while not upright (head/back landing), or collapsed."""
    touching = _any_contact(env, "robot_mat_contact")
    tilted = T._upright(env) < math.cos(max_tilt)
    low = T._height_above_mat(env) < min_height
    return (touching & tilted) | (low & touching)


# ── Observations ─────────────────────────────────────────────────────────────

def flip_cue(env: ManagerBasedRlEnv) -> torch.Tensor:
    """6-D body_command slot: [remaining fraction, 0, completed, 0, 0, 0]."""
    _update_flip(env)
    rem = 1.0 - torch.clamp(env._flip_max / TWO_PI, 0.0, 1.0)
    out = torch.zeros(env.num_envs, 6, device=env.device)
    out[:, 0] = rem
    out[:, 2] = (env._flip_max >= FLIP_DONE).float()
    return out


def flip_critic_state(env: ManagerBasedRlEnv) -> torch.Tensor:
    _update_flip(env)
    return torch.stack([env._flip_accum / TWO_PI, env._flip_max / TWO_PI,
                        env._flip_landed.float()], dim=1)


# ── Reset ────────────────────────────────────────────────────────────────────

def reset_flip(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    midflip_prob: float = 0.6,
    drop_min: float = 0.35,
    drop_max: float = 0.75,
    mid_angle: tuple = (math.radians(30.0), math.radians(330.0)),
    mid_omega: tuple = (5.0, 12.0),
    mid_height: tuple = (0.25, 0.55),
    mid_vz: tuple = (-1.5, 2.0),
    tuck_range: tuple = (0.0, 1.0),
):
    """Stage-1 drop for everyone, then overwrite a slice with mid-flip airborne states."""
    if env_ids is None or len(env_ids) == 0:
        return
    _flip_state(env)
    dev = env.device
    env_ids = env_ids.to(dev, dtype=torch.long)
    T.reset_tramp_drop(env, env_ids, drop_min=drop_min, drop_max=drop_max)
    env._flip_accum[env_ids] = 0.0
    env._flip_max[env_ids] = 0.0
    env._flip_paid[env_ids] = 0.0
    env._flip_landed[env_ids] = False
    env._flip_bonus_paid[env_ids] = False

    is_mid = torch.rand(len(env_ids), device=dev) < midflip_prob
    mid = env_ids[is_mid]
    n = len(mid)
    if n == 0:
        return

    def U(lo, hi):
        return torch.rand(n, device=dev) * (hi - lo) + lo

    d = env.sim.data
    th = U(*mid_angle)
    yaw = U(-math.pi, math.pi)
    # quat = yaw(z) * pitch(y): forward rotation th about body +y
    cy, sy = torch.cos(yaw / 2), torch.sin(yaw / 2)
    cp, sp = torch.cos(th / 2), torch.sin(th / 2)
    quat = torch.stack([cy * cp, -sy * sp, cy * sp, sy * cp], dim=1)
    h = U(*mid_height)
    q_mat = env.sim.data.qpos[mid, int(env.scene["tramp"].indexing.joint_q_adr[0])]
    d.qpos[mid, 0] = U(-0.08, 0.08)
    d.qpos[mid, 1] = U(-0.08, 0.08)
    d.qpos[mid, 2] = T.MAT_TOP + q_mat + h
    d.qpos[mid, 3:7] = quat
    d.qvel[mid, 0:3] = 0.0
    d.qvel[mid, 2] = U(*mid_vz)
    d.qvel[mid, 3:6] = 0.0
    d.qvel[mid, 4] = U(*mid_omega)  # body-frame omega_y = forward flip

    robot = env.scene["robot"]
    servo_ids = microduck_mdp._servo_joint_ids(env, robot)
    u = U(*tuck_range)
    for jnt_idx, angle in TUCK_OVERRIDES.items():
        if jnt_idx in (5, 6):  # keep the head neutral in the air
            continue
        col = 7 + servo_ids[jnt_idx]
        home = d.qpos[mid, col]
        d.qpos[mid, col] = home + u * (angle - home)

    env._flip_accum[mid] = th
    env._flip_max[mid] = th
    env._flip_paid[mid] = th


# ── Env cfg ──────────────────────────────────────────────────────────────────

MIDFLIP_STAGES = [
    {"step": 0,         "params": {"midflip_prob": 0.7}},
    {"step": 800 * 24,  "params": {"midflip_prob": 0.5}},
    {"step": 1600 * 24, "params": {"midflip_prob": 0.3}},
]


def make_tramp_flip_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = T.make_tramp_land_env_cfg(play=play)
    cfg.episode_length_s = 6.0 if play else EPISODE_LENGTH_S

    robot_mat = ContactSensorCfg(
        name="robot_mat_contact",
        primary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
        secondary=ContactMatch(mode="body", pattern="mat", entity="tramp"),
        fields=("found",),
        reduce="none",
        num_slots=1,
    )
    cfg.scene.sensors = tuple(cfg.scene.sensors) + (robot_mat,)

    # Landing terms only after the flip; standing still before it earns little.
    for name in ("tramp_stand", "tramp_settle", "tramp_upright", "tramp_pose"):
        cfg.rewards.pop(name, None)
    cfg.rewards["tramp_alive"].weight = 0.2
    cfg.rewards["flip_progress"] = RewardTermCfg(func=flip_progress, weight=10.0)
    cfg.rewards["flip_landing_bonus"] = RewardTermCfg(func=flip_landing_bonus, weight=10.0)
    cfg.rewards["after_flip_stand"] = RewardTermCfg(func=after_flip_stand, weight=2.0)
    cfg.rewards["after_flip_settle"] = RewardTermCfg(func=after_flip_settle, weight=2.0)
    cfg.rewards["after_flip_upright"] = RewardTermCfg(func=after_flip_upright, weight=1.0)
    cfg.rewards["after_flip_pose"] = RewardTermCfg(func=after_flip_pose, weight=0.5)
    cfg.rewards["flip_sideways"] = RewardTermCfg(func=flip_sideways_rate, weight=-0.02)
    cfg.rewards["tramp_terminated"].weight = -250.0

    cfg.terminations.pop("tramp_fell", None)
    cfg.terminations["flip_crash"] = TerminationTermCfg(func=flip_crash, time_out=False)

    for grp in ("actor", "critic"):
        cfg.observations[grp].terms["body_command"] = ObservationTermCfg(func=flip_cue)
    cfg.observations["critic"].terms["flip_state"] = ObservationTermCfg(func=flip_critic_state)

    cfg.events.pop("reset_tramp_drop", None)
    cfg.events["reset_flip"] = EventTermCfg(func=reset_flip, mode="reset",
                                            params=dict(MIDFLIP_STAGES[0]["params"]))
    cfg.curriculum.pop("drop_height", None)
    cfg.curriculum["midflip_mix"] = CurriculumTermCfg(
        func=microduck_mdp.event_param_curriculum,
        params={"event_name": "reset_flip", "param_stages": MIDFLIP_STAGES},
    )
    if play:
        cfg.events["reset_flip"].params.update({"midflip_prob": 0.0, "drop_min": 0.55, "drop_max": 0.65})
        cfg.curriculum.pop("midflip_mix", None)
    return cfg


TrampFlipRlCfg = deepcopy(T.TrampLandRlCfg)
TrampFlipRlCfg.experiment_name = "microduck_tramp_flip"
TrampFlipRlCfg.run_name = "tramp_flip"
TrampFlipRlCfg.max_iterations = 6000

register_mjlab_task(
    task_id=TASK_ID,
    env_cfg=make_tramp_flip_env_cfg(),
    play_env_cfg=make_tramp_flip_env_cfg(play=True),
    rl_cfg=TrampFlipRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
