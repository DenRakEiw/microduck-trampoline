"""Trampoline Stage 2e: after the flip landing, stand up straight again.

Registers ``Mjlab-Tramp-FlipStand-MicroDuck``: the Stage-2b board task
(``tramp_flip_board``) plus two penalties that only start after the landing.
Without them the 2b/2c policy stays in its tuck after landing: trunk ~25 deg
forward, legs ~45 deg off the HOME pose, neck folded. The Stage-2 pose term
(exp kernel, std 0.5 on the mean squared joint error) is almost zero that far
from HOME and gives no pull back.

Both penalties ramp in over RAMP_S after the landing, so bent knees that
absorb the impact stay free:
  after_land_pose = -ramp * mean((q - q_HOME)^2)      [rad^2]
  after_land_tilt = -ramp * tilt^2                     [rad^2]

Same observations and actions as 2b, so a 2b/2c checkpoint loads as is.
Training episodes are 5 s instead of 4 s so there is time to stand up.

Fine-tune from the best 2c checkpoint:
    python train_tramp.py train Mjlab-Tramp-FlipStand-MicroDuck --env.scene.num-envs 4096 \
        --agent.resume True --agent.load-run '^<2c run dir>$' --agent.load-checkpoint 'model_9200\\.pt'
"""

from __future__ import annotations

import math
import sys
from copy import deepcopy
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import RewardTermCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab_microduck.tasks import MicroduckOnPolicyRunner

import tramp_flip as F
import tramp_flip_board as B
import tramp_task as T

TASK_ID = "Mjlab-Tramp-FlipStand-MicroDuck"
RAMP_S = 0.5
EPISODE_LENGTH_S = 5.0


def _land_ramp(env: ManagerBasedRlEnv) -> torch.Tensor:
    """0 at the landing step, 1 after RAMP_S; 0 before landing."""
    F._update_flip(env)
    step = int(env.common_step_counter)
    if not hasattr(env, "_land_steps"):
        env._land_steps = torch.zeros(env.num_envs, device=env.device)
        env._land_last_step = -1
    if step != env._land_last_step:
        env._land_steps = torch.where(env._flip_landed, env._land_steps + 1.0,
                                      torch.zeros_like(env._land_steps))
        env._land_last_step = step
    return torch.clamp(env._land_steps * env.step_dt / RAMP_S, 0.0, 1.0)


def after_land_pose(env: ManagerBasedRlEnv) -> torch.Tensor:
    robot = env.scene["robot"]
    dev2 = ((robot.data.joint_pos - robot.data.default_joint_pos) ** 2).mean(dim=1)
    return _land_ramp(env) * dev2


def after_land_tilt(env: ManagerBasedRlEnv) -> torch.Tensor:
    tilt = torch.arccos(torch.clamp(T._upright(env), 0.0, 1.0))
    return _land_ramp(env) * tilt**2


def after_land_head(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Neck/head joints only: 2e still ends with the neck folded ~130 deg off HOME."""
    robot = env.scene["robot"]
    if not hasattr(env, "_head_ids"):
        env._head_ids, _ = robot.find_joints([r".*neck.*", r".*head.*"])
    ids = env._head_ids
    dq = robot.data.joint_pos[:, ids] - robot.data.default_joint_pos[:, ids]
    return _land_ramp(env) * (dq**2).mean(dim=1)


def make_tramp_flip_stand_env_cfg(play: bool = False):
    cfg = B.make_tramp_flip_board_env_cfg(play=play)
    if not play:
        cfg.episode_length_s = EPISODE_LENGTH_S
        cfg.events["reset_flip_board"].params["board_prob"] = 0.7
    cfg.rewards["after_land_pose"] = RewardTermCfg(func=after_land_pose, weight=-3.0)
    cfg.rewards["after_land_tilt"] = RewardTermCfg(func=after_land_tilt, weight=-3.0)
    return cfg


# Stage 2f: same terms, 3-4x stronger, plus a separate head term.
TASK_ID_2F = "Mjlab-Tramp-FlipStand2-MicroDuck"


def make_tramp_flip_stand2_env_cfg(play: bool = False):
    cfg = make_tramp_flip_stand_env_cfg(play=play)
    cfg.rewards["after_land_pose"].weight = -10.0
    cfg.rewards["after_land_tilt"].weight = -12.0
    cfg.rewards["after_land_head"] = RewardTermCfg(func=after_land_head, weight=-3.0)
    return cfg


TrampFlipStandRlCfg = deepcopy(B.TrampFlipBoardRlCfg)
TrampFlipStandRlCfg.experiment_name = "microduck_tramp_flip"   # resume from the 2c run dir
TrampFlipStandRlCfg.run_name = "tramp_flip_stand"
TrampFlipStandRlCfg.max_iterations = 1500

register_mjlab_task(
    task_id=TASK_ID,
    env_cfg=make_tramp_flip_stand_env_cfg(),
    play_env_cfg=make_tramp_flip_stand_env_cfg(play=True),
    rl_cfg=TrampFlipStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

TrampFlipStand2RlCfg = deepcopy(TrampFlipStandRlCfg)
TrampFlipStand2RlCfg.run_name = "tramp_flip_stand2"
TrampFlipStand2RlCfg.max_iterations = 2000

register_mjlab_task(
    task_id=TASK_ID_2F,
    env_cfg=make_tramp_flip_stand2_env_cfg(),
    play_env_cfg=make_tramp_flip_stand2_env_cfg(play=True),
    rl_cfg=TrampFlipStand2RlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)


# Stage 2g: 2f failed by reward hacking. Large negative per-step penalties after
# the landing made ending the episode attractive: the policy finished the flip
# and then dropped onto the mat on purpose (flip_crash), 0/64. 2g uses only
# positive, bounded bonuses after the landing, so staying up and standing
# straight pays and an early end costs the bonus.
TASK_ID_2G = "Mjlab-Tramp-FlipStand3-MicroDuck"
UP_STD = 0.35      # rad, ~20 deg trunk tilt -> exp(-1)
POSE_VAR = 0.25    # rad^2 on mean sq joint error (34 deg rms -> 0.25, 11 deg -> 0.86)
HEAD_VAR = 0.5     # rad^2 on mean sq neck/head error


def after_land_upright_bonus(env: ManagerBasedRlEnv) -> torch.Tensor:
    tilt = torch.arccos(torch.clamp(T._upright(env), 0.0, 1.0))
    return _land_ramp(env) * torch.exp(-(tilt / UP_STD) ** 2)


def after_land_pose_bonus(env: ManagerBasedRlEnv) -> torch.Tensor:
    robot = env.scene["robot"]
    dev2 = ((robot.data.joint_pos - robot.data.default_joint_pos) ** 2).mean(dim=1)
    return _land_ramp(env) * torch.exp(-dev2 / POSE_VAR)


def after_land_head_bonus(env: ManagerBasedRlEnv) -> torch.Tensor:
    robot = env.scene["robot"]
    if not hasattr(env, "_head_ids"):
        env._head_ids, _ = robot.find_joints([r".*neck.*", r".*head.*"])
    ids = env._head_ids
    dq = robot.data.joint_pos[:, ids] - robot.data.default_joint_pos[:, ids]
    return _land_ramp(env) * torch.exp(-(dq**2).mean(dim=1) / HEAD_VAR)


def _nan_safe(f):
    """A world that explodes for one step gave NaN critic observations and
    rsl_rl stopped the 2g run at it 10375. nan_state resets that world on the
    next step; until then it sees zeros instead of NaN."""
    def g(env, **kw):
        return torch.nan_to_num(f(env, **kw), nan=0.0, posinf=0.0, neginf=0.0)
    g.__name__ = getattr(f, "__name__", "obs")
    return g


def make_tramp_flip_stand3_env_cfg(play: bool = False):
    cfg = make_tramp_flip_stand_env_cfg(play=play)
    for group in cfg.observations.values():
        for term in group.terms.values():
            term.func = _nan_safe(term.func)
    cfg.rewards.pop("after_land_pose")
    cfg.rewards.pop("after_land_tilt")
    cfg.rewards["after_land_upright_bonus"] = RewardTermCfg(func=after_land_upright_bonus, weight=2.0)
    cfg.rewards["after_land_pose_bonus"] = RewardTermCfg(func=after_land_pose_bonus, weight=2.0)
    cfg.rewards["after_land_head_bonus"] = RewardTermCfg(func=after_land_head_bonus, weight=1.0)
    return cfg


TrampFlipStand3RlCfg = deepcopy(TrampFlipStandRlCfg)
TrampFlipStand3RlCfg.run_name = "tramp_flip_stand3"
TrampFlipStand3RlCfg.max_iterations = 2000

register_mjlab_task(
    task_id=TASK_ID_2G,
    env_cfg=make_tramp_flip_stand3_env_cfg(),
    play_env_cfg=make_tramp_flip_stand3_env_cfg(play=True),
    rl_cfg=TrampFlipStand3RlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
