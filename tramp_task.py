"""Trampoline Stage 1: drop onto the bouncing mat, land, settle, stand.

Registers ``Mjlab-Tramp-Land-MicroDuck``. Lives outside the mjlab_microduck package:
import this module before mjlab's train/play (see train_tramp.py).

Training scene = robot + a trampoline entity (a mocap base with a 0.84 m
square mat on a vertical slide-joint spring, k=600 N/m, same numbers as the
show arena in arena.py). MuJoCo forbids planes on moving bodies, so the mat
is a thin box; leaving the round mat (r > 0.40 m) terminates the episode.
Everything sits at the world origin (env_spacing 0, worlds do not interact).

The base config is the roulade env (61-D actor layout, DR, symmetry, the
sim2real regularisers); its roll-specific rewards/events/curriculum are
removed and replaced by the landing set below.
"""

from __future__ import annotations

import math

import mujoco
import torch

from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.registry import register_mjlab_task

from mjlab_microduck.tasks import MicroduckOnPolicyRunner
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_roulade_env_cfg import (
    MicroduckRouladeRlCfg,
    make_microduck_roulade_env_cfg,
)

# ── Trampoline (keep in sync with arena.py) ──────────────────────────────────
MAT_TOP = 0.30          # mat surface height at rest (unloaded)
MAT_HALF = 0.42         # square collision box half size
MAT_HT = 0.01           # box half thickness
MAT_R = 0.40            # usable radius: beyond this the episode ends
MAT_K = 600.0
MAT_C = 0.05
MAT_MASS = 0.10
MAT_TRAVEL = (-0.20, 0.04)
MAT_SOLREF = (0.004, 1.0)

STAND_Z = 0.115         # trunk_base height above the surface when standing (roulade, measured)
EPISODE_LENGTH_S = 4.0
G = 9.81

TASK_ID = "Mjlab-Tramp-Land-MicroDuck"


def get_trampoline_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    spec.modelname = "trampoline"
    base = spec.worldbody.add_body(name="tramp_base", pos=(0, 0, 0))
    mat = base.add_body(name="mat", pos=(0, 0, MAT_TOP - MAT_HT))
    mat.add_joint(
        name="mat_z",
        type=mujoco.mjtJoint.mjJNT_SLIDE,
        axis=(0, 0, 1),
        stiffness=MAT_K,
        damping=MAT_C,
        range=MAT_TRAVEL,
        limited=mujoco.mjtLimited.mjLIMITED_TRUE,
    )
    mat.mass = MAT_MASS
    mat.inertia = (0.006, 0.006, 0.012)
    mat.explicitinertial = True
    mat.add_geom(
        name="mat_col",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(MAT_HALF, MAT_HALF, MAT_HT),
        solref=MAT_SOLREF,
        rgba=(0.16, 0.2, 0.42, 1.0),
        friction=(1.0, 0.005, 0.0001),
    )
    return spec


TRAMPOLINE_CFG = EntityCfg(
    spec_fn=get_trampoline_spec,
    init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0), joint_pos={"mat_z": 0.0}),
    articulation=EntityArticulationInfoCfg(actuators=()),
)


# ── Helpers ──────────────────────────────────────────────────────────────────

def _mat_q(env: ManagerBasedRlEnv) -> tuple[torch.Tensor, torch.Tensor]:
    tramp = env.scene["tramp"]
    qa = int(tramp.indexing.joint_q_adr[0])
    va = int(tramp.indexing.joint_v_adr[0])
    return env.sim.data.qpos[:, qa], env.sim.data.qvel[:, va]


def _height_above_mat(env: ManagerBasedRlEnv) -> torch.Tensor:
    robot = env.scene["robot"]
    q, _ = _mat_q(env)
    return robot.data.root_link_pos_w[:, 2] - (MAT_TOP + q)


def _radius(env: ManagerBasedRlEnv) -> torch.Tensor:
    robot = env.scene["robot"]
    return torch.linalg.norm(robot.data.root_link_pos_w[:, :2], dim=1)


def _upright(env: ManagerBasedRlEnv) -> torch.Tensor:
    robot = env.scene["robot"]
    return torch.clamp(-robot.data.projected_gravity_b[:, 2], 0.0, 1.0)


# ── Events ───────────────────────────────────────────────────────────────────

def reset_tramp_drop(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    drop_min: float = 0.0,
    drop_max: float = 0.15,
    vx_range: tuple = (-0.1, 0.5),
    vy_range: tuple = (-0.15, 0.15),
    tilt_max: float = math.radians(10.0),
    omega_max: float = 0.5,
    land_noise: float = 0.06,
    mat_vel_max: float = 0.0,
):
    """Spawn the duck in the air so that it lands near the mat center.

    drop = free-fall height of the feet above the mat surface. The spawn is
    shifted back along the sampled horizontal velocity by v * t_fall, so the
    touchdown point is the center +- land_noise (the board hand-off lands at
    x~+0.05 in the arena). Yaw is random (the round mat has no front).
    """
    if env_ids is None or len(env_ids) == 0:
        return
    dev = env.device
    env_ids = env_ids.to(dev, dtype=torch.long)
    n = len(env_ids)

    def U(lo, hi, size=n):
        return torch.rand(size, device=dev) * (hi - lo) + lo

    drop = U(drop_min, drop_max)
    t_fall = torch.sqrt(2.0 * drop / G)
    yaw = U(-math.pi, math.pi)
    pitch = U(-tilt_max, tilt_max)
    roll = U(-tilt_max, tilt_max)
    vbx = U(*vx_range)
    vby = U(*vy_range)
    cy, sy = torch.cos(yaw), torch.sin(yaw)
    vwx = vbx * cy - vby * sy
    vwy = vbx * sy + vby * cy

    x = -vwx * t_fall + U(-land_noise, land_noise)
    y = -vwy * t_fall + U(-land_noise, land_noise)
    z = MAT_TOP + STAND_Z + 0.005 + drop

    hy, hp, hr = yaw * 0.5, pitch * 0.5, roll * 0.5
    cY, sY = torch.cos(hy), torch.sin(hy)
    cP, sP = torch.cos(hp), torch.sin(hp)
    cR, sR = torch.cos(hr), torch.sin(hr)
    qw = cR * cP * cY + sR * sP * sY
    qx = sR * cP * cY - cR * sP * sY
    qy = cR * sP * cY + sR * cP * sY
    qz = cR * cP * sY - sR * sP * cY

    d = env.sim.data
    d.qpos[env_ids, 0] = x
    d.qpos[env_ids, 1] = y
    d.qpos[env_ids, 2] = z
    d.qpos[env_ids, 3:7] = torch.stack([qw, qx, qy, qz], dim=1)
    d.qvel[env_ids, 0] = vwx
    d.qvel[env_ids, 1] = vwy
    d.qvel[env_ids, 2] = 0.0
    d.qvel[env_ids, 3:6] = (torch.rand(n, 3, device=dev) * 2 - 1) * omega_max

    tramp = env.scene["tramp"]
    qa = int(tramp.indexing.joint_q_adr[0])
    va = int(tramp.indexing.joint_v_adr[0])
    d.qpos[env_ids, qa] = -MAT_MASS * G / MAT_K
    d.qvel[env_ids, va] = U(-mat_vel_max, mat_vel_max) if mat_vel_max > 0 else 0.0


# ── Rewards ──────────────────────────────────────────────────────────────────

def tramp_alive(env: ManagerBasedRlEnv) -> torch.Tensor:
    return torch.ones(env.num_envs, device=env.device)


def tramp_upright(env: ManagerBasedRlEnv) -> torch.Tensor:
    return _upright(env)


def tramp_stand(env: ManagerBasedRlEnv, std: float = 0.03) -> torch.Tensor:
    """Standing height above the (moving) mat surface x uprightness^2."""
    h = _height_above_mat(env)
    return torch.exp(-((h - STAND_Z) / std) ** 2) * _upright(env) ** 2


def tramp_settle(env: ManagerBasedRlEnv, std: float = 0.04, vel_std: float = 0.3) -> torch.Tensor:
    """Standing AND still: kills the free re-bounce once landed."""
    robot = env.scene["robot"]
    h = _height_above_mat(env)
    v2 = (robot.data.root_link_lin_vel_w ** 2).sum(dim=1)
    w2 = (robot.data.root_link_ang_vel_w[:, :2] ** 2).sum(dim=1)
    return (
        torch.exp(-((h - STAND_Z) / std) ** 2)
        * torch.exp(-v2 / vel_std**2)
        * torch.exp(-w2 / 4.0)
        * _upright(env)
    )


def tramp_center(env: ManagerBasedRlEnv, std: float = 0.15) -> torch.Tensor:
    return torch.exp(-((_radius(env) / std) ** 2))


def tramp_pose(env: ManagerBasedRlEnv, std: float = 0.5) -> torch.Tensor:
    """Joints near the default (HOME) pose, gated on being near standing height."""
    robot = env.scene["robot"]
    dev2 = ((robot.data.joint_pos - robot.data.default_joint_pos) ** 2).mean(dim=1)
    h = _height_above_mat(env)
    gate = torch.exp(-((h - STAND_Z) / 0.04) ** 2)
    return torch.exp(-dev2 / std**2) * gate


def tramp_terminated(env: ManagerBasedRlEnv) -> torch.Tensor:
    return (env.termination_manager.terminated & ~env.termination_manager.time_outs).float()


# ── Terminations ─────────────────────────────────────────────────────────────

def tramp_fell(env: ManagerBasedRlEnv, max_tilt: float = math.radians(60.0), min_height: float = 0.05):
    tilted = _upright(env) < math.cos(max_tilt)
    low = _height_above_mat(env) < min_height
    return tilted | low


def tramp_off_mat(env: ManagerBasedRlEnv, radius: float = MAT_R):
    robot = env.scene["robot"]
    out = _radius(env) > radius
    below = robot.data.root_link_pos_w[:, 2] < MAT_TOP + MAT_TRAVEL[0]
    return out | below


# ── Critic-only observations ─────────────────────────────────────────────────

def obs_mat_state(env: ManagerBasedRlEnv) -> torch.Tensor:
    q, v = _mat_q(env)
    return torch.stack([q * 10.0, v], dim=1)


def obs_tramp_pose(env: ManagerBasedRlEnv) -> torch.Tensor:
    robot = env.scene["robot"]
    p = robot.data.root_link_pos_w
    return torch.stack([p[:, 0], p[:, 1], _height_above_mat(env)], dim=1)


# ── Env cfg ──────────────────────────────────────────────────────────────────

DROP_STAGES = [
    {"step": 0,          "params": {"drop_min": 0.00, "drop_max": 0.15}},
    {"step": 600 * 24,   "params": {"drop_min": 0.00, "drop_max": 0.30}},
    {"step": 1200 * 24,  "params": {"drop_min": 0.00, "drop_max": 0.45}},
    {"step": 1800 * 24,  "params": {"drop_min": 0.05, "drop_max": 0.60}},
    {"step": 2600 * 24,  "params": {"drop_min": 0.10, "drop_max": 0.75}},
]


def make_tramp_land_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_roulade_env_cfg(play=play)

    robot_cfg = cfg.scene.entities["robot"]
    cfg.scene.entities = {"robot": robot_cfg, "tramp": TRAMPOLINE_CFG}
    cfg.scene.env_spacing = 0.0
    cfg.scene.terrain.env_spacing = 0.0
    cfg.sim.nconmax = 60
    cfg.episode_length_s = EPISODE_LENGTH_S

    mat_match = ContactMatch(mode="body", pattern="mat", entity="tramp")
    feet_mat = ContactSensorCfg(
        name="feet_ground_contact",
        primary=ContactMatch(
            mode="geom",
            pattern=r"^(left_foot_collision|right_foot_collision)$",
            entity="robot",
        ),
        secondary=mat_match,
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
    )
    self_collision = ContactSensorCfg(
        name="self_collision",
        primary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
        fields=("found",),
        reduce="none",
        num_slots=1,
    )
    cfg.scene.sensors = (feet_mat, self_collision)

    # ── Rewards: drop the roll set, keep the regularisers ──
    for name in list(cfg.rewards.keys()):
        if name.startswith("roulade_"):
            del cfg.rewards[name]
    cfg.rewards["arrival_damping"].weight = 0.0
    cfg.rewards["tramp_alive"] = RewardTermCfg(func=tramp_alive, weight=0.5)
    cfg.rewards["tramp_upright"] = RewardTermCfg(func=tramp_upright, weight=1.0)
    cfg.rewards["tramp_stand"] = RewardTermCfg(func=tramp_stand, weight=2.0)
    cfg.rewards["tramp_settle"] = RewardTermCfg(func=tramp_settle, weight=2.0)
    cfg.rewards["tramp_center"] = RewardTermCfg(func=tramp_center, weight=0.5)
    cfg.rewards["tramp_pose"] = RewardTermCfg(func=tramp_pose, weight=0.5)
    cfg.rewards["tramp_terminated"] = RewardTermCfg(func=tramp_terminated, weight=-100.0)

    # ── Terminations ──
    cfg.terminations.pop("out_of_terrain_bounds", None)
    cfg.terminations["tramp_fell"] = TerminationTermCfg(func=tramp_fell, time_out=False)
    cfg.terminations["tramp_off_mat"] = TerminationTermCfg(func=tramp_off_mat, time_out=False)

    # ── Critic sees the mat ──
    cfg.observations["critic"].terms["mat_state"] = ObservationTermCfg(func=obs_mat_state)
    cfg.observations["critic"].terms["tramp_pose"] = ObservationTermCfg(func=obs_tramp_pose)

    # ── Events: own spawn replaces reset_base + roulade spawn ──
    cfg.events.pop("set_roulade_state", None)
    cfg.events.pop("reset_base", None)
    cfg.events["reset_robot_joints"].params["position_range"] = (-0.05, 0.05)
    cfg.events["reset_tramp_drop"] = EventTermCfg(
        func=reset_tramp_drop,
        mode="reset",
        params=dict(DROP_STAGES[0]["params"]),
    )

    # ── Curriculum ──
    cfg.curriculum.pop("roulade_spawn_mix", None)
    cfg.curriculum["drop_height"] = CurriculumTermCfg(
        func=microduck_mdp.event_param_curriculum,
        params={"event_name": "reset_tramp_drop", "param_stages": DROP_STAGES},
    )
    cfg.curriculum.pop("arrival_damping_weight", None)

    if play:
        cfg.events["reset_tramp_drop"].params.update(DROP_STAGES[-1]["params"])
        cfg.curriculum.pop("drop_height", None)
        cfg.episode_length_s = 8.0
    return cfg


from copy import deepcopy
TrampLandRlCfg = deepcopy(MicroduckRouladeRlCfg)
TrampLandRlCfg.experiment_name = "microduck_tramp_land"
TrampLandRlCfg.run_name = "tramp_land"
TrampLandRlCfg.max_iterations = 4000
TrampLandRlCfg.save_interval = 200
TrampLandRlCfg.logger = "tensorboard"

register_mjlab_task(
    task_id=TASK_ID,
    env_cfg=make_tramp_land_env_cfg(),
    play_env_cfg=make_tramp_land_env_cfg(play=True),
    rl_cfg=TrampLandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
