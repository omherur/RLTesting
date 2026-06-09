import gymnasium as gym
from stable_baselines3 import PPO, SAC, A2C
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.callbacks import BaseCallback
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import warnings
warnings.filterwarnings("ignore")

# ─── Configuration ───────────────────────────────────────────────────────────
ENVIRONMENTS = ["Pendulum-v1", "MountainCarContinuous-v0"]
ALGORITHMS   = {"PPO": PPO, "SAC": SAC, "A2C": A2C}
TIMESTEPS    = 150_000
N_TRIALS     = 3
EVAL_EPISODES = 10
COLORS       = {"PPO": "#378ADD", "SAC": "#1D9E75", "A2C": "#D85A30"}

# ─── Callback to record reward during training ───────────────────────────────
class RewardCallback(BaseCallback):
    def __init__(self, eval_env, eval_freq=5000, verbose=0):
        super().__init__(verbose)
        self.eval_env   = eval_env
        self.eval_freq  = eval_freq
        self.timesteps  = []
        self.rewards    = []

    def _on_step(self):
        if self.n_calls % self.eval_freq == 0:
            mean_r, _ = evaluate_policy(
                self.model, self.eval_env,
                n_eval_episodes=5, warn=False
            )
            self.timesteps.append(self.num_timesteps)
            self.rewards.append(mean_r)
        return True

# ─── Training loop ───────────────────────────────────────────────────────────
# results[env][algo] = {
#   "curves": [ (timesteps_list, rewards_list), ... ],  # one per trial
#   "final_means": [...], "final_stds": [...]
# }
results = {env: {algo: {"curves": [], "final_means": [], "final_stds": []}
                 for algo in ALGORITHMS}
           for env in ENVIRONMENTS}

for env_name in ENVIRONMENTS:
    print(f"\n{'='*55}")
    print(f"  Environment: {env_name}")
    print(f"{'='*55}")
    for algo_name, AlgoClass in ALGORITHMS.items():
        for trial in range(1, N_TRIALS + 1):
            print(f"  {algo_name}  trial {trial}/{N_TRIALS} ...", end=" ", flush=True)
            train_env = gym.make(env_name)
            eval_env  = gym.make(env_name)

            cb = RewardCallback(eval_env, eval_freq=5000)
            model = AlgoClass("MlpPolicy", train_env, verbose=0)
            model.learn(total_timesteps=TIMESTEPS, callback=cb)

            mean_r, std_r = evaluate_policy(
                model, eval_env,
                n_eval_episodes=EVAL_EPISODES, warn=False
            )
            results[env_name][algo_name]["curves"].append(
                (cb.timesteps, cb.rewards)
            )
            results[env_name][algo_name]["final_means"].append(mean_r)
            results[env_name][algo_name]["final_stds"].append(std_r)
            print(f"reward = {mean_r:.1f} ± {std_r:.1f}")

            train_env.close()
            eval_env.close()

# ─── Figure 1: Learning curves (mean ± std across trials) ────────────────────
fig1, axes1 = plt.subplots(1, 2, figsize=(14, 5))
fig1.suptitle("Figure 1 — Learning Curves Across Training Steps",
              fontsize=14, fontweight="bold")

for col, env_name in enumerate(ENVIRONMENTS):
    ax = axes1[col]
    for algo_name in ALGORITHMS:
        curves = results[env_name][algo_name]["curves"]
        # interpolate all trials onto a common x grid
        x_common = np.linspace(0, TIMESTEPS, 50)
        interp = []
        for (ts, rs) in curves:
            if len(ts) > 1:
                interp.append(np.interp(x_common, ts, rs))
        if interp:
            arr  = np.array(interp)
            mean = arr.mean(axis=0)
            std  = arr.std(axis=0)
            c = COLORS[algo_name]
            ax.plot(x_common, mean, label=algo_name, color=c, linewidth=2)
            ax.fill_between(x_common, mean - std, mean + std,
                            alpha=0.2, color=c)
    ax.set_title(env_name, fontsize=12)
    ax.set_xlabel("Training timesteps")
    ax.set_ylabel("Mean reward")
    ax.legend()
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig1_learning_curves.png", dpi=150)
print("\nSaved: fig1_learning_curves.png")

# ─── Figure 2: Final performance bar chart (both environments) ───────────────
fig2, axes2 = plt.subplots(1, 2, figsize=(12, 5))
fig2.suptitle("Figure 2 — Final Mean Reward by Algorithm",
              fontsize=14, fontweight="bold")

for col, env_name in enumerate(ENVIRONMENTS):
    ax = axes2[col]
    algo_names = list(ALGORITHMS.keys())
    means = [np.mean(results[env_name][a]["final_means"]) for a in algo_names]
    stds  = [np.std(results[env_name][a]["final_means"])  for a in algo_names]
    bars  = ax.bar(algo_names, means, yerr=stds, capsize=6,
                   color=[COLORS[a] for a in algo_names], alpha=0.85)
    ax.set_title(env_name, fontsize=12)
    ax.set_xlabel("Algorithm")
    ax.set_ylabel("Mean reward (averaged over trials)")
    ax.grid(axis="y", alpha=0.3)
    for bar, m in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + (max(means) - min(means)) * 0.02,
                f"{m:.0f}", ha="center", va="bottom", fontsize=10)

plt.tight_layout()
plt.savefig("fig2_final_performance.png", dpi=150)
print("Saved: fig2_final_performance.png")

# ─── Figure 3: Sample efficiency — reward per 1k timesteps ───────────────────
fig3, axes3 = plt.subplots(1, 2, figsize=(12, 5))
fig3.suptitle("Figure 3 — Sample Efficiency (Reward per 1k Timesteps)",
              fontsize=14, fontweight="bold")

for col, env_name in enumerate(ENVIRONMENTS):
    ax = axes3[col]
    algo_names = list(ALGORITHMS.keys())
    efficiency = []
    for a in algo_names:
        fm = np.mean(results[env_name][a]["final_means"])
        efficiency.append(fm / (TIMESTEPS / 1000))
    bars = ax.bar(algo_names, efficiency,
                  color=[COLORS[a] for a in algo_names], alpha=0.85)
    ax.set_title(env_name, fontsize=12)
    ax.set_xlabel("Algorithm")
    ax.set_ylabel("Reward per 1k training steps")
    ax.grid(axis="y", alpha=0.3)
    for bar, e in zip(bars, efficiency):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() * 1.01,
                f"{e:.2f}", ha="center", va="bottom", fontsize=10)

plt.tight_layout()
plt.savefig("fig3_sample_efficiency.png", dpi=150)
print("Saved: fig3_sample_efficiency.png")

# ─── Figure 4: Trial variance heatmap ────────────────────────────────────────
fig4, axes4 = plt.subplots(1, 2, figsize=(10, 4))
fig4.suptitle("Figure 4 — Performance Variance Across Trials (Std Dev)",
              fontsize=14, fontweight="bold")

for col, env_name in enumerate(ENVIRONMENTS):
    ax = axes4[col]
    algo_names = list(ALGORITHMS.keys())
    matrix = np.array([
        results[env_name][a]["final_means"] for a in algo_names
    ])
    im = ax.imshow(matrix, aspect="auto", cmap="YlGnBu")
    ax.set_xticks(range(N_TRIALS))
    ax.set_xticklabels([f"Trial {i+1}" for i in range(N_TRIALS)])
    ax.set_yticks(range(len(algo_names)))
    ax.set_yticklabels(algo_names)
    ax.set_title(env_name, fontsize=11)
    for i in range(len(algo_names)):
        for j in range(N_TRIALS):
            ax.text(j, i, f"{matrix[i,j]:.0f}",
                    ha="center", va="center", fontsize=9, color="black")
    plt.colorbar(im, ax=ax, label="Mean reward")

plt.tight_layout()
plt.savefig("fig4_trial_heatmap.png", dpi=150)
print("Saved: fig4_trial_heatmap.png")

# ─── Figure 5: Combined summary dashboard ────────────────────────────────────
fig5 = plt.figure(figsize=(16, 10))
fig5.suptitle("Research Summary Dashboard — RL Algorithm Comparison",
              fontsize=16, fontweight="bold")
gs = gridspec.GridSpec(2, 3, figure=fig5, hspace=0.45, wspace=0.35)

for col, env_name in enumerate(ENVIRONMENTS):
    ax_curve = fig5.add_subplot(gs[0, col])
    for algo_name in ALGORITHMS:
        curves = results[env_name][algo_name]["curves"]
        x_common = np.linspace(0, TIMESTEPS, 50)
        interp = []
        for (ts, rs) in curves:
            if len(ts) > 1:
                interp.append(np.interp(x_common, ts, rs))
        if interp:
            arr  = np.array(interp)
            mean = arr.mean(axis=0)
            std  = arr.std(axis=0)
            c = COLORS[algo_name]
            ax_curve.plot(x_common, mean, label=algo_name, color=c, linewidth=2)
            ax_curve.fill_between(x_common, mean-std, mean+std, alpha=0.15, color=c)
    ax_curve.set_title(f"Learning curve\n{env_name}", fontsize=10)
    ax_curve.set_xlabel("Timesteps", fontsize=8)
    ax_curve.set_ylabel("Reward", fontsize=8)
    ax_curve.legend(fontsize=8)
    ax_curve.grid(alpha=0.3)

ax_bar = fig5.add_subplot(gs[1, :2])
x = np.arange(len(ALGORITHMS))
width = 0.35
for i, env_name in enumerate(ENVIRONMENTS):
    algo_names = list(ALGORITHMS.keys())
    means = [np.mean(results[env_name][a]["final_means"]) for a in algo_names]
    stds  = [np.std(results[env_name][a]["final_means"])  for a in algo_names]
    offset = (i - 0.5) * width
    ax_bar.bar(x + offset, means, width, yerr=stds, capsize=4,
               label=env_name, alpha=0.8)
ax_bar.set_xticks(x)
ax_bar.set_xticklabels(list(ALGORITHMS.keys()))
ax_bar.set_title("Final performance comparison across environments", fontsize=10)
ax_bar.set_ylabel("Mean reward")
ax_bar.legend(fontsize=8)
ax_bar.grid(axis="y", alpha=0.3)

ax_rank = fig5.add_subplot(gs[1, 2])
algo_names = list(ALGORITHMS.keys())
rankings = {a: 0 for a in algo_names}
for env_name in ENVIRONMENTS:
    means = {a: np.mean(results[env_name][a]["final_means"]) for a in algo_names}
    sorted_algos = sorted(means, key=means.get, reverse=True)
    for rank, a in enumerate(sorted_algos):
        rankings[a] += rank + 1
avg_ranks = [rankings[a] / len(ENVIRONMENTS) for a in algo_names]
bars = ax_rank.barh(algo_names, avg_ranks,
                    color=[COLORS[a] for a in algo_names], alpha=0.85)
ax_rank.set_title("Average rank\n(lower = better)", fontsize=10)
ax_rank.set_xlabel("Average rank across environments")
ax_rank.grid(axis="x", alpha=0.3)

plt.savefig("fig5_dashboard.png", dpi=150)
print("Saved: fig5_dashboard.png")

# ─── Simulation: render best algorithm on Pendulum ───────────────────────────
print("\nTraining best model for simulation...")
best_algo = min(rankings, key=rankings.get)
print(f"Best overall algorithm: {best_algo} — running live simulation...")

sim_env = gym.make("Pendulum-v1", render_mode="human")
AlgoClass = ALGORITHMS[best_algo]
sim_model = AlgoClass("MlpPolicy", gym.make("Pendulum-v1"), verbose=0)
sim_model.learn(total_timesteps=TIMESTEPS)

obs, _ = sim_env.reset()
total_reward = 0
for _ in range(500):
    action, _ = sim_model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, _ = sim_env.step(action)
    total_reward += reward
    sim_env.render()
    if terminated or truncated:
        obs, _ = sim_env.reset()

sim_env.close()
print(f"\nSimulation complete. Total reward: {total_reward:.1f}")
print("\nAll done! Files saved:")
print("  fig1_learning_curves.png")
print("  fig2_final_performance.png")
print("  fig3_sample_efficiency.png")
print("  fig4_trial_heatmap.png")
print("  fig5_dashboard.png")
