"""Smoke test: build the Stage-1 env, step zero/random actions, print stats."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import mjlab.tasks  # noqa
import tramp_task
from mjlab.envs import ManagerBasedRlEnv

cfg = tramp_task.make_tramp_land_env_cfg()
cfg.scene.num_envs = int(sys.argv[1]) if len(sys.argv) > 1 else 64
for k in ("drop_min", "drop_max"):
    pass
cfg.events["reset_tramp_drop"].params.update({"drop_min": 0.5, "drop_max": 0.6})
cfg.curriculum.pop("drop_height", None)
env = ManagerBasedRlEnv(cfg, device="cuda:0")
obs, _ = env.reset()
print({k: tuple(v.shape) for k, v in obs.items()})
print("rewards:", list(env.reward_manager._term_names))
print("terminations:", env.termination_manager.active_terms)
n = env.num_envs
act = torch.zeros(n, env.action_manager.total_action_dim, device=env.device)
hmin = []; matmin = 0.0; done_ct = 0; t0 = time.time()
sums = {}
for i in range(200):
    obs, rew, term, trunc, extras = env.step(act)
    h = tramp_task._height_above_mat(env); q, _ = tramp_task._mat_q(env)
    matmin = min(matmin, float(q.min()))
    done_ct += int(term.sum())
    if i % 10 == 0:
        print(f"t={i*env.step_dt:4.2f} h_mean={float(h.mean()):.3f} h_min={float(h.min()):.3f} mat_q={float(q.mean()):+.3f} up={float(tramp_task._upright(env).mean()):.2f} rew={float(rew.mean()):+.3f} term={int(term.sum())}")
steps = 200 * n
print(f"mat min {matmin:.3f}, terminations {done_ct}, {steps/(time.time()-t0):.0f} env-steps/s")
print("episode reward terms:", {k: round(float(v.mean()), 3) for k, v in env.reward_manager._episode_sums.items()})
