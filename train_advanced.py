import gymnasium as gym
from gymnasium import spaces
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from stable_baselines3 import PPO, SAC, A2C
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
import warnings
warnings.filterwarnings("ignore")

# ─── Configuration ────────────────────────────────────────────────────────────
ALGORITHMS      = {"PPO": PPO, "SAC": SAC, "A2C": A2C}
COLORS          = {"PPO": "#378ADD", "SAC": "#1D9E75", "A2C": "#D85A30"}
TIMESTEPS       = 150_000
TRANSFER_STEPS  = 75_000   # fine-tuning steps after transfer
N_TRIALS        = 3
EVAL_EPISODES   = 10
ENERGY_WEIGHT   = 0.5      # equal balance: 0.5 task + 0.5 energy

# ─── Custom Energy-Aware Wrapper ──────────────────────────────────────────────
class EnergyAwareWrapper(gym.Wrapper):
    """
    Wraps a continuous control environment and modifies the reward to equally
    penalize energy consumption alongside task performance.

    new_reward = (1 - ENERGY_WEIGHT) * task_reward
               - ENERGY_WEIGHT       * energy_cost

    energy_cost = sum of squared action values (torque/force applied)
    This mirrors real prosthetic design constraints where battery life matters.
    """
    def __init__(self, env, energy_weight=0.5):
        super().__init__(env)
        self.energy_weight = energy_weight

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        energy_cost  = float(np.sum(np.square(action)))
        task_reward  = float(reward)
        # normalise energy cost to roughly same scale as task reward
        norm_energy  = energy_cost / (self.action_space.shape[0] *
                                      float(self.action_space.high.max()) ** 2)
        new_reward   = ((1 - self.energy_weight) * task_reward
                        - self.energy_weight     * norm_energy * 100)
        info["task_reward"]   = task_reward
        info["energy_cost"]   = energy_cost
        info["energy_reward"] = new_reward
        return obs, new_reward, terminated, truncated, info


# ─── Reward Callback ──────────────────────────────────────────────────────────
class RewardCallback(BaseCallback):
    def __init__(self, eval_env, eval_freq=5000, verbose=0):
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


# ─── Helper: train one model and return (model, callback) ────────────────────
def train_model(AlgoClass, env, timesteps, label=""):
    eval_env = gym.make(env.unwrapped.spec.id) if hasattr(env, "unwrapped") else env
    if isinstance(env, EnergyAwareWrapper):
        eval_env = EnergyAwareWrapper(eval_env, ENERGY_WEIGHT)
    cb    = RewardCallback(eval_env, eval_freq=5000)
    model = AlgoClass("MlpPolicy", env, verbose=0)
    model.learn(total_timesteps=timesteps, callback=cb)
    mean_r, std_r = evaluate_policy(
        model, eval_env, n_eval_episodes=EVAL_EPISODES, warn=False
    )
    eval_env.close()
    return model, cb, mean_r, std_r


# ─── Helper: average curves across trials ─────────────────────────────────────
def average_curves(curves, n_points=50):
    x = np.linspace(0, TIMESTEPS, n_points)
    interp = []
    for (ts, rs) in curves:
        if len(ts) > 1:
            interp.append(np.interp(x, ts, rs))
    if not interp:
        return x, np.zeros(n_points), np.zeros(n_points)
    arr = np.array(interp)
    return x, arr.mean(axis=0), arr.std(axis=0)


print("\n" + "="*60)
print("  EXPERIMENT 1: Energy-Aware Reward Function")
print("="*60)

# results_energy[env_name][algo] = {curves, final_means, final_stds}
energy_envs = ["Pendulum-v1", "MountainCarContinuous-v0", "LunarLanderContinuous-v3"]
results_energy = {
    env: {algo: {"curves": [], "final_means": [], "final_stds": []}
          for algo in ALGORITHMS}
    for env in energy_envs
}

for env_name in energy_envs:
    print(f"\n  Environment: {env_name}")
    for algo_name, AlgoClass in ALGORITHMS.items():
        for trial in range(1, N_TRIALS + 1):
            print(f"    {algo_name} trial {trial}/{N_TRIALS} ...", end=" ", flush=True)
            base_env  = gym.make(env_name)
            train_env = EnergyAwareWrapper(base_env, ENERGY_WEIGHT)
            model, cb, mean_r, std_r = train_model(
                AlgoClass, train_env, TIMESTEPS
            )
            results_energy[env_name][algo_name]["curves"].append(
                (cb.timesteps, cb.rewards)
            )
            results_energy[env_name][algo_name]["final_means"].append(mean_r)
            results_energy[env_name][algo_name]["final_stds"].append(std_r)
            print(f"reward = {mean_r:.1f} ± {std_r:.1f}")
            train_env.close()


print("\n" + "="*60)
print("  EXPERIMENT 2: Transfer Learning (Both Directions)")
print("="*60)

# transfer_results[direction][algo] = {
#   "scratch_curves": [...], "transfer_curves": [...],
#   "scratch_final": float, "transfer_final": float
# }
directions = [
    ("Pendulum-v1",            "MountainCarContinuous-v0"),
    ("MountainCarContinuous-v0", "Pendulum-v1"),
]
transfer_results = {}

for (src_name, tgt_name) in directions:
    direction_key = f"{src_name} → {tgt_name}"
    print(f"\n  Direction: {direction_key}")
    transfer_results[direction_key] = {
        algo: {
            "scratch_curves":   [],
            "transfer_curves":  [],
            "scratch_finals":   [],
            "transfer_finals":  [],
        }
        for algo in ALGORITHMS
    }

    for algo_name, AlgoClass in ALGORITHMS.items():
        for trial in range(1, N_TRIALS + 1):
            print(f"    {algo_name} trial {trial}/{N_TRIALS}")

            # — train from scratch on target —
            print(f"      scratch on {tgt_name} ...", end=" ", flush=True)
            tgt_env_scratch = gym.make(tgt_name)
            _, cb_scratch, scratch_mean, _ = train_model(
                AlgoClass, tgt_env_scratch, TRANSFER_STEPS
            )
            tgt_env_scratch.close()
            print(f"reward = {scratch_mean:.1f}")

            # — pre-train on source —
            print(f"      pre-train on {src_name} ...", end=" ", flush=True)
            src_env = gym.make(src_name)
            src_model, _, _, _ = train_model(AlgoClass, src_env, TIMESTEPS)
            src_env.close()
            print("done")

            # — fine-tune on target —
            print(f"      fine-tune on {tgt_name} ...", end=" ", flush=True)
            tgt_env_ft  = gym.make(tgt_name)
            eval_env_ft = gym.make(tgt_name)
            cb_ft       = RewardCallback(eval_env_ft, eval_freq=2500)
            src_model.set_env(make_vec_env(tgt_name, n_envs=1))
            src_model.learn(
                total_timesteps=TRANSFER_STEPS,
                callback=cb_ft,
                reset_num_timesteps=True
            )
            transfer_mean, _ = evaluate_policy(
                src_model, eval_env_ft,
                n_eval_episodes=EVAL_EPISODES, warn=False
            )
            tgt_env_ft.close()
            eval_env_ft.close()
            print(f"reward = {transfer_mean:.1f}")

            tr = transfer_results[direction_key][algo_name]
            tr["scratch_curves"].append(
                (cb_scratch.timesteps, cb_scratch.rewards)
            )
            tr["transfer_curves"].append(
                (cb_ft.timesteps, cb_ft.rewards)
            )
            tr["scratch_finals"].append(scratch_mean)
            tr["transfer_finals"].append(transfer_mean)


# ═══════════════════════════════════════════════════════════════════════════════
#  FIGURES
# ═══════════════════════════════════════════════════════════════════════════════

# ─── Fig 6: Energy-aware learning curves ──────────────────────────────────────
fig6, axes6 = plt.subplots(1, 3, figsize=(18, 5))
fig6.suptitle(
    "Figure 6 — Energy-Aware Reward: Learning Curves\n"
    f"(Task weight = {1-ENERGY_WEIGHT:.0%}, Energy penalty weight = {ENERGY_WEIGHT:.0%})",
    fontsize=13, fontweight="bold"
)
for col, env_name in enumerate(energy_envs):
    ax = axes6[col]
    for algo_name in ALGORITHMS:
        x, mean, std = average_curves(
            results_energy[env_name][algo_name]["curves"]
        )
        c = COLORS[algo_name]
        ax.plot(x, mean, label=algo_name, color=c, linewidth=2)
        ax.fill_between(x, mean - std, mean + std, alpha=0.18, color=c)
    ax.set_title(env_name, fontsize=11)
    ax.set_xlabel("Training timesteps")
    ax.set_ylabel("Energy-aware reward")
    ax.legend()
    ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("fig6_energy_curves.png", dpi=150)
print("\nSaved: fig6_energy_curves.png")


# ─── Fig 7: Energy vs baseline final performance comparison ───────────────────
# (requires baseline results from train_agent.py — load from saved text if
#  available, otherwise just plot energy results with a note)
fig7, axes7 = plt.subplots(1, 3, figsize=(18, 5))
fig7.suptitle(
    "Figure 7 — Energy-Aware Final Performance by Algorithm",
    fontsize=13, fontweight="bold"
)
for col, env_name in enumerate(energy_envs):
    ax = axes7[col]
    algo_names = list(ALGORITHMS.keys())
    means = [np.mean(results_energy[env_name][a]["final_means"])
             for a in algo_names]
    stds  = [np.std(results_energy[env_name][a]["final_means"])
             for a in algo_names]
    bars  = ax.bar(algo_names, means, yerr=stds, capsize=6,
                   color=[COLORS[a] for a in algo_names], alpha=0.85)
    ax.set_title(env_name, fontsize=11)
    ax.set_xlabel("Algorithm")
    ax.set_ylabel("Mean energy-aware reward")
    ax.grid(axis="y", alpha=0.3)
    for bar, m in zip(bars, means):
        ypos = bar.get_height() + abs(max(means) - min(means)) * 0.02
        ax.text(bar.get_x() + bar.get_width() / 2,
                ypos, f"{m:.0f}",
                ha="center", va="bottom", fontsize=10)
plt.tight_layout()
plt.savefig("fig7_energy_final.png", dpi=150)
print("Saved: fig7_energy_final.png")


# ─── Fig 8: Transfer learning curves (both directions) ────────────────────────
fig8, axes8 = plt.subplots(2, len(ALGORITHMS), figsize=(15, 9))
fig8.suptitle(
    "Figure 8 — Transfer Learning: Scratch vs Fine-Tuned (Both Directions)",
    fontsize=13, fontweight="bold"
)
for row, (src_name, tgt_name) in enumerate(directions):
    direction_key = f"{src_name} → {tgt_name}"
    for col, algo_name in enumerate(ALGORITHMS):
        ax = axes8[row, col]
        tr = transfer_results[direction_key][algo_name]

        x_s, m_s, std_s = average_curves(tr["scratch_curves"],  n_points=30)
        x_t, m_t, std_t = average_curves(tr["transfer_curves"], n_points=30)

        ax.plot(x_s, m_s, label="Scratch",    color="#888780", linewidth=2, linestyle="--")
        ax.fill_between(x_s, m_s-std_s, m_s+std_s, alpha=0.15, color="#888780")

        ax.plot(x_t, m_t, label="Fine-tuned", color=COLORS[algo_name], linewidth=2)
        ax.fill_between(x_t, m_t-std_t, m_t+std_t, alpha=0.18, color=COLORS[algo_name])

        if row == 0:
            ax.set_title(algo_name, fontsize=11, fontweight="bold")
        ax.set_xlabel("Fine-tuning timesteps", fontsize=9)
        ax.set_ylabel(f"Reward\n({tgt_name[:12]})", fontsize=8)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        if col == 0:
            ax.annotate(
                f"{src_name[:14]} →\n{tgt_name[:14]}",
                xy=(0, 0.5), xycoords="axes fraction",
                xytext=(-60, 0), textcoords="offset points",
                fontsize=8, va="center", color="#444441",
                rotation=90
            )
plt.tight_layout()
plt.savefig("fig8_transfer_curves.png", dpi=150)
print("Saved: fig8_transfer_curves.png")


# ─── Fig 9: Transfer learning gain bar chart ──────────────────────────────────
fig9, axes9 = plt.subplots(1, 2, figsize=(13, 5))
fig9.suptitle(
    "Figure 9 — Transfer Learning Gain Over Scratch\n"
    "(positive = transfer helped, negative = transfer hurt)",
    fontsize=13, fontweight="bold"
)
for row, (src_name, tgt_name) in enumerate(directions):
    ax = axes9[row]
    direction_key = f"{src_name} → {tgt_name}"
    algo_names    = list(ALGORITHMS.keys())
    gains = []
    errs  = []
    for a in algo_names:
        tr       = transfer_results[direction_key][a]
        s_mean   = np.mean(tr["scratch_finals"])
        t_mean   = np.mean(tr["transfer_finals"])
        gain     = t_mean - s_mean
        err      = np.std(tr["transfer_finals"])
        gains.append(gain)
        errs.append(err)
    bar_colors = [COLORS[a] for a in algo_names]
    bars = ax.bar(algo_names, gains, yerr=errs, capsize=6,
                  color=bar_colors, alpha=0.85)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_title(f"{src_name[:16]} → {tgt_name[:22]}", fontsize=10)
    ax.set_xlabel("Algorithm")
    ax.set_ylabel("Reward gain from transfer")
    ax.grid(axis="y", alpha=0.3)
    for bar, g in zip(bars, gains):
        ypos = bar.get_height() + (max(gains) - min(gains)) * 0.02 if g >= 0 \
               else bar.get_height() - (max(gains) - min(gains)) * 0.05
        ax.text(bar.get_x() + bar.get_width() / 2,
                ypos, f"{g:+.0f}",
                ha="center", va="bottom", fontsize=10)
plt.tight_layout()
plt.savefig("fig9_transfer_gain.png", dpi=150)
print("Saved: fig9_transfer_gain.png")


# ─── Fig 10: Master summary dashboard ─────────────────────────────────────────
fig10 = plt.figure(figsize=(18, 12))
fig10.suptitle(
    "Figure 10 — Complete Research Summary Dashboard\n"
    "Baseline vs Energy-Aware vs Transfer Learning",
    fontsize=15, fontweight="bold"
)
gs = gridspec.GridSpec(3, 3, figure=fig10, hspace=0.55, wspace=0.38)

# row 0: energy learning curves
for col, env_name in enumerate(energy_envs):
    ax = fig10.add_subplot(gs[0, col])
    for algo_name in ALGORITHMS:
        x, mean, std = average_curves(
            results_energy[env_name][algo_name]["curves"]
        )
        c = COLORS[algo_name]
        ax.plot(x, mean, label=algo_name, color=c, linewidth=1.8)
        ax.fill_between(x, mean-std, mean+std, alpha=0.15, color=c)
    ax.set_title(f"Energy reward\n{env_name}", fontsize=9)
    ax.set_xlabel("Timesteps", fontsize=8)
    ax.set_ylabel("Reward", fontsize=8)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

# row 0 col 2: energy final bar (Pendulum only for space)
ax_e = fig10.add_subplot(gs[0, 2])
env_name    = "Pendulum-v1"
algo_names  = list(ALGORITHMS.keys())
means_e     = [np.mean(results_energy[env_name][a]["final_means"]) for a in algo_names]
ax_e.bar(algo_names, means_e,
         color=[COLORS[a] for a in algo_names], alpha=0.85)
ax_e.set_title("Energy final\nPendulum-v1", fontsize=9)
ax_e.set_ylabel("Mean reward", fontsize=8)
ax_e.grid(axis="y", alpha=0.3)

# row 1-2: transfer gain for both directions
for row_offset, (src_name, tgt_name) in enumerate(directions):
    direction_key = f"{src_name} → {tgt_name}"
    ax_tg = fig10.add_subplot(gs[1 + row_offset, :2])
    algo_names = list(ALGORITHMS.keys())
    gains = [np.mean(transfer_results[direction_key][a]["transfer_finals"]) -
             np.mean(transfer_results[direction_key][a]["scratch_finals"])
             for a in algo_names]
    errs  = [np.std(transfer_results[direction_key][a]["transfer_finals"])
             for a in algo_names]
    ax_tg.bar(algo_names, gains, yerr=errs, capsize=5,
              color=[COLORS[a] for a in algo_names], alpha=0.85)
    ax_tg.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax_tg.set_title(
        f"Transfer gain: {src_name[:14]} → {tgt_name[:22]}", fontsize=9
    )
    ax_tg.set_ylabel("Reward gain", fontsize=8)
    ax_tg.grid(axis="y", alpha=0.3)

# asymmetry panel
ax_asym = fig10.add_subplot(gs[1:, 2])
dir_labels = [f"{s[:8]}→\n{t[:8]}" for s, t in directions]
for algo_name in ALGORITHMS:
    vals = []
    for (src_name, tgt_name) in directions:
        dk   = f"{src_name} → {tgt_name}"
        gain = (np.mean(transfer_results[dk][algo_name]["transfer_finals"]) -
                np.mean(transfer_results[dk][algo_name]["scratch_finals"]))
        vals.append(gain)
    ax_asym.plot(dir_labels, vals, marker="o", label=algo_name,
                 color=COLORS[algo_name], linewidth=2)
ax_asym.axhline(0, color="black", linewidth=0.8, linestyle="--")
ax_asym.set_title("Transfer asymmetry\nby algorithm", fontsize=9)
ax_asym.set_ylabel("Reward gain", fontsize=8)
ax_asym.legend(fontsize=7)
ax_asym.grid(alpha=0.3)

plt.savefig("fig10_master_dashboard.png", dpi=150)
print("Saved: fig10_master_dashboard.png")

print("\n" + "="*60)
print("  All experiments complete! Files saved:")
print("    fig6_energy_curves.png")
print("    fig7_energy_final.png")
print("    fig8_transfer_curves.png")
print("    fig9_transfer_gain.png")
print("    fig10_master_dashboard.png")
print("="*60)
