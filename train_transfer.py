import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from stable_baselines3 import PPO, SAC, A2C
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.callbacks import BaseCallback
import warnings
warnings.filterwarnings("ignore")

# ─── Configuration ────────────────────────────────────────────────────────────
ALGORITHMS     = {"PPO": PPO, "SAC": SAC, "A2C": A2C}
COLORS         = {"PPO": "#378ADD", "SAC": "#1D9E75", "A2C": "#D85A30"}
ENVIRONMENTS   = ["Pendulum-v1", "MountainCarContinuous-v0", "LunarLanderContinuous-v3"]
PRETRAIN_STEPS = 150_000   # steps on standard reward
FINETUNE_STEPS = 75_000    # steps fine-tuning on energy-aware reward
SCRATCH_STEPS  = 75_000    # steps training energy-aware from scratch
N_TRIALS       = 3
EVAL_EPISODES  = 10
ENERGY_WEIGHT  = 0.5

# ─── Energy-Aware Wrapper ─────────────────────────────────────────────────────
class EnergyAwareWrapper(gym.Wrapper):
    """
    Replaces native reward with equal-weighted combination of
    task reward and normalized energy penalty (squared action magnitude).
    """
    def __init__(self, env, energy_weight=0.5):
        super().__init__(env)
        self.energy_weight = energy_weight

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        energy_cost = float(np.sum(np.square(action)))
        norm_energy = energy_cost / (
            self.action_space.shape[0] *
            float(self.action_space.high.max()) ** 2
        )
        new_reward = (
            (1 - self.energy_weight) * float(reward)
            - self.energy_weight * norm_energy * 100
        )
        info["task_reward"]  = float(reward)
        info["energy_cost"]  = energy_cost
        return obs, new_reward, terminated, truncated, info


# ─── Reward Callback ──────────────────────────────────────────────────────────
class RewardCallback(BaseCallback):
    def __init__(self, eval_env, eval_freq=2500, verbose=0):
        super().__init__(verbose)
        self.eval_env  = eval_env
        self.eval_freq = eval_freq
        self.timesteps = []
        self.rewards   = []

    def _on_step(self):
        if self.n_calls % self.eval_freq == 0:
            mean_r, _ = evaluate_policy(
                self.model, self.eval_env,
                n_eval_episodes=5, warn=False
            )
            self.timesteps.append(self.num_timesteps)
            self.rewards.append(mean_r)
        return True


# ─── Helper: average curves across trials ────────────────────────────────────
def average_curves(curves, total_steps, n_points=40):
    x = np.linspace(0, total_steps, n_points)
    interp = []
    for (ts, rs) in curves:
        if len(ts) > 1:
            interp.append(np.interp(x, ts, rs))
    if not interp:
        return x, np.zeros(n_points), np.zeros(n_points)
    arr = np.array(interp)
    return x, arr.mean(axis=0), arr.std(axis=0)


# ─── Results storage ──────────────────────────────────────────────────────────
# transfer_results[env][algo] = {
#   scratch_curves, scratch_finals,
#   finetune_curves, finetune_finals
# }
transfer_results = {
    env: {
        algo: {
            "scratch_curves":   [],
            "scratch_finals":   [],
            "finetune_curves":  [],
            "finetune_finals":  [],
        }
        for algo in ALGORITHMS
    }
    for env in ENVIRONMENTS
}

print("\n" + "="*60)
print("  EXPERIMENT 3: Reward-Structure Transfer Learning")
print("  (Baseline reward → Energy-Aware reward, same environment)")
print("="*60)

for env_name in ENVIRONMENTS:
    print(f"\n  Environment: {env_name}")
    for algo_name, AlgoClass in ALGORITHMS.items():
        for trial in range(1, N_TRIALS + 1):
            print(f"    {algo_name} trial {trial}/{N_TRIALS}")
            tr = transfer_results[env_name][algo_name]

            # ── Scratch: train energy-aware from scratch ──────────────────
            print(f"      scratch (energy-aware) ...", end=" ", flush=True)
            scratch_env      = EnergyAwareWrapper(gym.make(env_name), ENERGY_WEIGHT)
            scratch_eval_env = EnergyAwareWrapper(gym.make(env_name), ENERGY_WEIGHT)
            cb_scratch       = RewardCallback(scratch_eval_env, eval_freq=2500)
            scratch_model    = AlgoClass("MlpPolicy", scratch_env, verbose=0)
            scratch_model.learn(total_timesteps=SCRATCH_STEPS, callback=cb_scratch)
            scratch_mean, _  = evaluate_policy(
                scratch_model, scratch_eval_env,
                n_eval_episodes=EVAL_EPISODES, warn=False
            )
            scratch_env.close()
            scratch_eval_env.close()
            print(f"reward = {scratch_mean:.1f}")

            # ── Pre-train: train on standard reward ───────────────────────
            print(f"      pre-train (standard reward) ...", end=" ", flush=True)
            pretrain_env   = gym.make(env_name)
            pretrain_model = AlgoClass("MlpPolicy", pretrain_env, verbose=0)
            pretrain_model.learn(total_timesteps=PRETRAIN_STEPS)
            pretrain_env.close()
            print("done")

            # ── Fine-tune: switch to energy-aware reward ──────────────────
            print(f"      fine-tune (energy-aware) ...", end=" ", flush=True)
            ft_env      = EnergyAwareWrapper(gym.make(env_name), ENERGY_WEIGHT)
            ft_eval_env = EnergyAwareWrapper(gym.make(env_name), ENERGY_WEIGHT)
            cb_ft       = RewardCallback(ft_eval_env, eval_freq=2500)

            # Re-wrap environment — observation space identical, safe to transfer
            pretrain_model.set_env(ft_env)
            pretrain_model.learn(
                total_timesteps=FINETUNE_STEPS,
                callback=cb_ft,
                reset_num_timesteps=True
            )
            ft_mean, _ = evaluate_policy(
                pretrain_model, ft_eval_env,
                n_eval_episodes=EVAL_EPISODES, warn=False
            )
            ft_env.close()
            ft_eval_env.close()
            print(f"reward = {ft_mean:.1f}")

            tr["scratch_curves"].append((cb_scratch.timesteps, cb_scratch.rewards))
            tr["scratch_finals"].append(scratch_mean)
            tr["finetune_curves"].append((cb_ft.timesteps, cb_ft.rewards))
            tr["finetune_finals"].append(ft_mean)


# ═══════════════════════════════════════════════════════════════════════════════
#  FIGURES
# ═══════════════════════════════════════════════════════════════════════════════

# ─── Fig 8: Transfer learning curves per environment ─────────────────────────
fig8, axes8 = plt.subplots(3, 3, figsize=(16, 12))
fig8.suptitle(
    "Figure 8 — Transfer Learning Curves\n"
    "Scratch (energy-aware) vs Fine-tuned (pre-trained on standard reward)",
    fontsize=13, fontweight="bold"
)
for row, env_name in enumerate(ENVIRONMENTS):
    for col, algo_name in enumerate(ALGORITHMS):
        ax = axes8[row, col]
        tr = transfer_results[env_name][algo_name]

        x_s, m_s, std_s = average_curves(tr["scratch_curves"],  SCRATCH_STEPS)
        x_f, m_f, std_f = average_curves(tr["finetune_curves"], FINETUNE_STEPS)

        ax.plot(x_s, m_s, label="Scratch",     color="#888780",
                linewidth=2, linestyle="--")
        ax.fill_between(x_s, m_s-std_s, m_s+std_s, alpha=0.15, color="#888780")

        ax.plot(x_f, m_f, label="Fine-tuned",  color=COLORS[algo_name],
                linewidth=2)
        ax.fill_between(x_f, m_f-std_f, m_f+std_f, alpha=0.18,
                        color=COLORS[algo_name])

        if row == 0:
            ax.set_title(algo_name, fontsize=11, fontweight="bold")
        if col == 0:
            ax.set_ylabel(env_name[:18], fontsize=8)
        ax.set_xlabel("Fine-tuning steps", fontsize=8)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig8_transfer_curves.png", dpi=150)
print("\nSaved: fig8_transfer_curves.png")


# ─── Fig 9: Transfer gain bar chart ──────────────────────────────────────────
fig9, axes9 = plt.subplots(1, 3, figsize=(16, 5))
fig9.suptitle(
    "Figure 9 — Transfer Gain per Algorithm and Environment\n"
    "(Fine-tuned final reward − Scratch final reward; positive = transfer helped)",
    fontsize=13, fontweight="bold"
)
for col, env_name in enumerate(ENVIRONMENTS):
    ax = axes9[col]
    algo_names = list(ALGORITHMS.keys())
    gains = []
    errs  = []
    for a in algo_names:
        tr    = transfer_results[env_name][a]
        gain  = np.mean(tr["finetune_finals"]) - np.mean(tr["scratch_finals"])
        err   = np.std(tr["finetune_finals"])
        gains.append(gain)
        errs.append(err)
    bars = ax.bar(algo_names, gains, yerr=errs, capsize=6,
                  color=[COLORS[a] for a in algo_names], alpha=0.85)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_title(env_name, fontsize=10)
    ax.set_xlabel("Algorithm")
    ax.set_ylabel("Reward gain from transfer")
    ax.grid(axis="y", alpha=0.3)
    for bar, g in zip(bars, gains):
        ypos = g + abs(max(gains) - min(gains)) * 0.03 if g >= 0 \
               else g - abs(max(gains) - min(gains)) * 0.06
        ax.text(bar.get_x() + bar.get_width() / 2,
                ypos, f"{g:+.0f}",
                ha="center", va="bottom", fontsize=10)

plt.tight_layout()
plt.savefig("fig9_transfer_gain.png", dpi=150)
print("Saved: fig9_transfer_gain.png")


# ─── Fig 10: Master summary dashboard ────────────────────────────────────────
fig10 = plt.figure(figsize=(18, 10))
fig10.suptitle(
    "Figure 10 — Transfer Learning Summary Dashboard\n"
    "Standard Reward Pre-training → Energy-Aware Fine-tuning",
    fontsize=14, fontweight="bold"
)
gs = gridspec.GridSpec(2, 3, figure=fig10, hspace=0.5, wspace=0.38)

# Top row: transfer gain per environment
for col, env_name in enumerate(ENVIRONMENTS):
    ax = fig10.add_subplot(gs[0, col])
    algo_names = list(ALGORITHMS.keys())
    gains = [
        np.mean(transfer_results[env_name][a]["finetune_finals"]) -
        np.mean(transfer_results[env_name][a]["scratch_finals"])
        for a in algo_names
    ]
    ax.bar(algo_names, gains,
           color=[COLORS[a] for a in algo_names], alpha=0.85)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_title(f"Transfer gain\n{env_name[:20]}", fontsize=9)
    ax.set_ylabel("Reward gain", fontsize=8)
    ax.grid(axis="y", alpha=0.3)

# Bottom row: per-algorithm gain across environments
ax_summary = fig10.add_subplot(gs[1, :])
env_labels  = [e[:18] for e in ENVIRONMENTS]
x           = np.arange(len(ENVIRONMENTS))
width       = 0.25
for i, algo_name in enumerate(ALGORITHMS):
    gains = [
        np.mean(transfer_results[env][algo_name]["finetune_finals"]) -
        np.mean(transfer_results[env][algo_name]["scratch_finals"])
        for env in ENVIRONMENTS
    ]
    errs = [
        np.std(transfer_results[env][algo_name]["finetune_finals"])
        for env in ENVIRONMENTS
    ]
    offset = (i - 1) * width
    ax_summary.bar(x + offset, gains, width, yerr=errs, capsize=4,
                   label=algo_name, color=COLORS[algo_name], alpha=0.85)

ax_summary.axhline(0, color="black", linewidth=0.8, linestyle="--")
ax_summary.set_xticks(x)
ax_summary.set_xticklabels(env_labels, fontsize=9)
ax_summary.set_title(
    "Transfer gain by algorithm across all environments", fontsize=11
)
ax_summary.set_ylabel("Reward gain from transfer")
ax_summary.legend(fontsize=9)
ax_summary.grid(axis="y", alpha=0.3)

plt.savefig("fig10_transfer_dashboard.png", dpi=150)
print("Saved: fig10_transfer_dashboard.png")

print("\n" + "="*60)
print("  All transfer learning experiments complete!")
print("  Files saved:")
print("    fig8_transfer_curves.png")
print("    fig9_transfer_gain.png")
print("    fig10_transfer_dashboard.png")
print("="*60)
