import numpy as np
import matplotlib.pyplot as plt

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
CAP          = -800  # cap for readability

fig7, ax7 = plt.subplots(figsize=(13, 6))
fig7.suptitle(
    "Figure 7 — Energy-Aware Performance: All Algorithms Across Environments\n"
    "(Values capped at -800 for readability; A2C MountainCar true mean = -18,231)",
    fontsize=12, fontweight="bold"
)

x     = np.arange(len(ALGORITHMS))
width = 0.25
env_colors = ["#4C72B0", "#DD8452", "#55A868"]
env_labels  = ["Pendulum-v1", "MountainCar-v0", "LunarLander-v3"]

for i, env_name in enumerate(ENVIRONMENTS):
    raw_means = [np.mean(results[env_name][a]) for a in ALGORITHMS]
    raw_stds  = [np.std(results[env_name][a])  for a in ALGORITHMS]
    # cap extreme values for display only
    display_means = [max(m, CAP) for m in raw_means]
    display_stds  = [s if display_means[j] > CAP else 0
                     for j, s in enumerate(raw_stds)]
    offset = (i - 1) * width
    bars = ax7.bar(x + offset, display_means, width,
                   yerr=display_stds, capsize=4,
                   label=env_labels[i], color=env_colors[i], alpha=0.82)
    # annotate true values
    for j, (bar, true_m, disp_m) in enumerate(zip(bars, raw_means, display_means)):
        label = f"{true_m:.0f}" if true_m > CAP else f"{true_m:,.0f}*"
        ypos  = disp_m - 30
        ax7.text(bar.get_x() + bar.get_width() / 2,
                 ypos, label,
                 ha="center", va="top", fontsize=8, color="white",
                 fontweight="bold")

ax7.set_xticks(x)
ax7.set_xticklabels(ALGORITHMS, fontsize=11)
ax7.set_ylabel("Mean energy-aware reward (capped at -800)")
ax7.set_xlabel("Algorithm")
ax7.set_ylim(CAP - 50, 50)
ax7.legend(fontsize=9)
ax7.grid(axis="y", alpha=0.3)
ax7.axhline(0, color="black", linewidth=0.8, linestyle="--")
ax7.text(0.99, 0.01, "* True value shown; bar capped for scale",
         transform=ax7.transAxes, fontsize=8, ha="right",
         va="bottom", color="gray")

plt.tight_layout()
plt.savefig("fig7_energy_comparison_fixed.png", dpi=150)
print("Saved: fig7_energy_comparison_fixed.png")
