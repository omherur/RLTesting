import numpy as np
import matplotlib.pyplot as plt

# ─── Raw results from terminal output ────────────────────────────────────────
COLORS = {"PPO": "#378ADD", "SAC": "#1D9E75", "A2C": "#D85A30"}

results = {
    "Pendulum-v1": {
        "PPO": [-599.7, -680.9, -553.6],
        "SAC": [-395.0, -397.5, -416.2],
        "A2C": [-625.9, -694.2, -540.0],
    },
    "MountainCarContinuous-v0": {
        "PPO": [-0.0, -0.1, -0.0],
        "SAC": [-0.3, -0.1, -0.1],
        "A2C": [-49999.9, -4693.9, -0.0],
    },
    "LunarLanderContinuous-v3": {
        "PPO": [-75.7, -52.3, -45.1],
        "SAC": [-54.9, -57.9, -62.0],
        "A2C": [-28.8, -118.6, -66.6],
    },
}

ENVIRONMENTS = list(results.keys())
ALGORITHMS   = ["PPO", "SAC", "A2C"]

# ─── Fig 6: Final performance bar chart (energy-aware) ───────────────────────
fig6, axes6 = plt.subplots(1, 3, figsize=(16, 5))
fig6.suptitle(
    "Figure 6 — Energy-Aware Final Performance by Algorithm\n"
    "(Equal weight: 50% task reward, 50% energy penalty)",
    fontsize=13, fontweight="bold"
)

for col, env_name in enumerate(ENVIRONMENTS):
    ax = axes6[col]
    means = [np.mean(results[env_name][a]) for a in ALGORITHMS]
    stds  = [np.std(results[env_name][a])  for a in ALGORITHMS]

    # cap extreme A2C MountainCar value for readability
    display_means = means.copy()
    display_stds  = stds.copy()
    note = ""
    if env_name == "MountainCarContinuous-v0":
        display_means[2] = -500
        display_stds[2]  = 0
        note = "* A2C mean = -18,231\n  (capped at -500 for scale)"

    bars = ax.bar(ALGORITHMS, display_means, yerr=display_stds,
                  capsize=6, color=[COLORS[a] for a in ALGORITHMS], alpha=0.85)
    ax.set_title(env_name, fontsize=10)
    ax.set_xlabel("Algorithm")
    ax.set_ylabel("Mean energy-aware reward")
    ax.grid(axis="y", alpha=0.3)

    for bar, m, dm in zip(bars, means, display_means):
        label_y = dm + abs(max(display_means) - min(display_means)) * 0.02
        ax.text(bar.get_x() + bar.get_width() / 2,
                label_y, f"{m:.0f}",
                ha="center", va="bottom", fontsize=9)

    if note:
        ax.text(0.98, 0.02, note, transform=ax.transAxes,
                fontsize=7, ha="right", va="bottom", color="gray")

plt.tight_layout()
plt.savefig("fig6_energy_final.png", dpi=150)
print("Saved: fig6_energy_final.png")


# ─── Fig 7: Grouped comparison across environments ───────────────────────────
fig7, ax7 = plt.subplots(figsize=(13, 6))
fig7.suptitle(
    "Figure 7 — Energy-Aware Performance: All Algorithms Across Environments\n"
    "(MountainCar A2C capped at -500 for readability; true mean = -18,231)",
    fontsize=12, fontweight="bold"
)

x     = np.arange(len(ALGORITHMS))
width = 0.25
env_colors = ["#4C72B0", "#DD8452", "#55A868"]

for i, env_name in enumerate(ENVIRONMENTS):
    means = [np.mean(results[env_name][a]) for a in ALGORITHMS]
    stds  = [np.std(results[env_name][a])  for a in ALGORITHMS]
    display_means = [max(m, -500) for m in means]
    offset = (i - 1) * width
    ax7.bar(x + offset, display_means, width, yerr=stds,
            capsize=4, label=env_name, color=env_colors[i], alpha=0.8)

ax7.set_xticks(x)
ax7.set_xticklabels(ALGORITHMS, fontsize=11)
ax7.set_ylabel("Mean energy-aware reward")
ax7.set_xlabel("Algorithm")
ax7.legend(fontsize=9)
ax7.grid(axis="y", alpha=0.3)
ax7.axhline(0, color="black", linewidth=0.8, linestyle="--")

plt.tight_layout()
plt.savefig("fig7_energy_comparison.png", dpi=150)
print("Saved: fig7_energy_comparison.png")


# ─── Fig 8: Ranking table ─────────────────────────────────────────────────────
fig8, ax8 = plt.subplots(figsize=(10, 4))
fig8.suptitle(
    "Figure 8 — Algorithm Rankings Under Energy-Aware Reward\n"
    "(Rank 1 = best performance per environment)",
    fontsize=12, fontweight="bold"
)

env_labels = ["Pendulum-v1", "MountainCar\nContinuous-v0", "LunarLander\nContinuous-v3", "Average\nRank"]
rank_data  = {}

for algo in ALGORITHMS:
    ranks = []
    for env_name in ENVIRONMENTS:
        means = {a: np.mean(results[env_name][a]) for a in ALGORITHMS}
        sorted_algos = sorted(means, key=means.get, reverse=True)
        ranks.append(sorted_algos.index(algo) + 1)
    avg_rank = np.mean(ranks)
    rank_data[algo] = ranks + [avg_rank]

matrix = np.array([[rank_data[a][i] for i in range(4)] for a in ALGORITHMS])
im     = ax8.imshow(matrix, aspect="auto", cmap="RdYlGn_r", vmin=1, vmax=3)

ax8.set_xticks(range(4))
ax8.set_xticklabels(env_labels, fontsize=9)
ax8.set_yticks(range(len(ALGORITHMS)))
ax8.set_yticklabels(ALGORITHMS, fontsize=10)

for i in range(len(ALGORITHMS)):
    for j in range(4):
        val = matrix[i, j]
        text = f"{val:.1f}" if j == 3 else f"{int(val)}"
        ax8.text(j, i, text, ha="center", va="center",
                 fontsize=11, fontweight="bold", color="black")

plt.colorbar(im, ax=ax8, label="Rank (1=best)")
plt.tight_layout()
plt.savefig("fig8_energy_rankings.png", dpi=150)
print("Saved: fig8_energy_rankings.png")

print("\nAll energy figures saved:")
print("  fig6_energy_final.png")
print("  fig7_energy_comparison.png")
print("  fig8_energy_rankings.png")
