"""Smoke test Stage 2: build env, zero actions, check flip accounting."""
import sys, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import mjlab.tasks  # noqa
import tramp_flip as F
from mjlab.envs import ManagerBasedRlEnv

cfg = F.make_tramp_flip_env_cfg()
cfg.scene.num_envs = 256
cfg.curriculum.pop("midflip_mix", None)
cfg.events["reset_flip"].params["midflip_prob"] = 0.7
env = ManagerBasedRlEnv(cfg, device="cuda:0")
obs, _ = env.reset()
print({k: tuple(v.shape) for k, v in obs.items()})
print("actor cue slots [55:61] env0..3:\n", obs["actor"][:4, 55:61])
act = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
crash = 0; done_flip = 0
for i in range(200):
    obs, rew, term, trunc, extras = env.step(act)
    crash += int(term.sum())
    if i % 20 == 0:
        print(f"t={i*env.step_dt:4.2f} max_deg mean={float(env._flip_max.mean())*57.3:6.1f} "
              f"completed={int((env._flip_max>=F.FLIP_DONE).sum())} landed={int(env._flip_landed.sum())} "
              f"rew={float(rew.mean()):+.3f} term={int(term.sum())}")
print("terminations total", crash)
print("episode sums:", {k: round(float(v.mean()), 3) for k, v in env.reward_manager._episode_sums.items() if v.abs().mean() > 0})
