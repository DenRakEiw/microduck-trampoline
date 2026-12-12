"""Run a trained policy in the (GPU) training env and save joint trajectories.

    python record_rollout.py Mjlab-Tramp-Land-MicroDuck path/to/model.pt out.npz [--envs 32] [--steps 400]

Saves per env: qpos of the robot (by joint name), the mat slide, done flags.
`render_policy_video.py` replays them kinematically in the full arena.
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
import tramp_task  # noqa: F401

ap = argparse.ArgumentParser()
ap.add_argument("task")
ap.add_argument("checkpoint")
ap.add_argument("out")
ap.add_argument("--envs", type=int, default=32)
ap.add_argument("--steps", type=int, default=400)
ap.add_argument("--seed", type=int, default=7)
a = ap.parse_args()

torch.manual_seed(a.seed)
env_cfg = load_env_cfg(a.task, play=True)
env_cfg.scene.num_envs = a.envs
env_cfg.seed = a.seed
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
qs, dones = [], []
with torch.inference_mode():
    for _ in range(a.steps):
        qs.append(env.sim.data.qpos.detach().cpu().numpy().copy())
        obs, _, d, _ = venv.step(policy(obs))
        dones.append(d.detach().cpu().numpy().copy())
np.savez_compressed(a.out, qpos=np.stack(qs), done=np.stack(dones), names=np.array(names),
                    adr=np.array(adr), dt=env.step_dt)
print("saved", a.out, np.stack(qs).shape, "joints:", names[:4], "...")
