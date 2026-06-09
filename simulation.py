import gymnasium as gym
from stable_baselines3 import SAC
from stable_baselines3.common.evaluation import evaluate_policy
import warnings
warnings.filterwarnings("ignore")

ENV_NAME  = "Pendulum-v1"
TIMESTEPS = 150_000

print("Training SAC on Pendulum-v1...")
print("This will take about 10-15 minutes.\n")

# ── Train ─────────────────────────────────────────────────────────────────────
train_env = gym.make(ENV_NAME)
model     = SAC("MlpPolicy", train_env, verbose=1)
model.learn(total_timesteps=TIMESTEPS)
train_env.close()

# ── Evaluate ──────────────────────────────────────────────────────────────────
eval_env  = gym.make(ENV_NAME)
mean_r, std_r = evaluate_policy(model, eval_env, n_eval_episodes=10, warn=False)
print(f"\nTrained SAC — mean reward: {mean_r:.1f} ± {std_r:.1f}")
eval_env.close()

# ── Simulate ──────────────────────────────────────────────────────────────────
print("\nOpening simulation window...")
print("Press Cmd+Shift+5 to start screen recording now!\n")

sim_env = gym.make(ENV_NAME, render_mode="human")
obs, _  = sim_env.reset()
total_reward = 0

for step in range(500):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, _ = sim_env.step(action)
    total_reward += reward
    sim_env.render()
    if terminated or truncated:
        obs, _ = sim_env.reset()

sim_env.close()
print(f"\nSimulation complete! Total reward: {total_reward:.1f}")
print("Save your screen recording and include it as a supplementary file.")
