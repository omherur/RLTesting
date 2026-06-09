import gymnasium as gym
from gymnasium.wrappers import RecordVideo
from stable_baselines3 import SAC
from stable_baselines3.common.evaluation import evaluate_policy
import pygame
import numpy as np
import warnings
warnings.filterwarnings("ignore")

ENV_NAME  = "Pendulum-v1"
TIMESTEPS = 150_000

# ── Train SAC ─────────────────────────────────────────────────────────────────
print("Training SAC on Pendulum-v1...")
print("This will take about 10-15 minutes.\n")
train_env = gym.make(ENV_NAME)
model     = SAC("MlpPolicy", train_env, verbose=0)
model.learn(total_timesteps=TIMESTEPS)
train_env.close()
print("Training complete! Starting simulation...\n")
print("Press Cmd+Shift+5 NOW to start your screen recording, then come back.")
input("Press ENTER when you're ready to start the simulation...\n")

# ── Pygame display setup ───────────────────────────────────────────────────────
pygame.init()
WIDTH, HEIGHT = 900, 650
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Reinforcement Learning — Pendulum Control")
clock  = pygame.time.Clock()

# fonts
font_large  = pygame.font.SysFont("Arial", 28, bold=True)
font_medium = pygame.font.SysFont("Arial", 20)
font_small  = pygame.font.SysFont("Arial", 16)

# colors
BG          = (15,  15,  25)
WHITE       = (255, 255, 255)
GRAY        = (160, 160, 160)
RED         = (220,  60,  60)
GREEN       = (50,  200, 100)
BLUE        = (80,  140, 220)
YELLOW      = (255, 210,  50)
ORANGE      = (255, 140,  40)
DARK_PANEL  = (30,  30,  50)
ACCENT      = (100, 100, 180)

def draw_pendulum(surface, angle, action, reward, step, total_reward,
                  phase_label, phase_color, action_history, reward_history):
    surface.fill(BG)

    # ── Header bar ────────────────────────────────────────────────────────────
    pygame.draw.rect(surface, DARK_PANEL, (0, 0, WIDTH, 56))
    pygame.draw.line(surface, ACCENT, (0, 56), (WIDTH, 56), 1)

    title = font_large.render("Reinforcement Learning — Pendulum Control Demo", True, WHITE)
    surface.blit(title, (WIDTH // 2 - title.get_width() // 2, 12))

    # ── Phase label ───────────────────────────────────────────────────────────
    phase_surf = font_large.render(phase_label, True, phase_color)
    pygame.draw.rect(surface, DARK_PANEL, (0, 60, WIDTH, 44))
    pygame.draw.line(surface, ACCENT, (0, 104), (WIDTH, 104), 1)
    surface.blit(phase_surf, (WIDTH // 2 - phase_surf.get_width() // 2, 68))

    # ── Pendulum pivot + rod ──────────────────────────────────────────────────
    pivot_x, pivot_y = WIDTH // 2, 330
    rod_len = 160

    # angle=0 means pointing down; upright is pi or -pi
    # gymnasium Pendulum: angle 0 = upright (top), so we draw accordingly
    end_x = pivot_x + rod_len * np.sin(angle)
    end_y = pivot_y - rod_len * np.cos(angle)

    # shadow
    pygame.draw.line(surface, (40, 40, 60),
                     (pivot_x+3, pivot_y+3), (int(end_x)+3, int(end_y)+3), 8)
    # rod
    rod_color = GREEN if abs(angle) < 0.15 else (YELLOW if abs(angle) < 0.5 else RED)
    pygame.draw.line(surface, rod_color,
                     (pivot_x, pivot_y), (int(end_x), int(end_y)), 7)
    # bob
    pygame.draw.circle(surface, rod_color, (int(end_x), int(end_y)), 14)
    pygame.draw.circle(surface, WHITE,     (int(end_x), int(end_y)), 14, 2)
    # pivot
    pygame.draw.circle(surface, GRAY,  (pivot_x, pivot_y), 10)
    pygame.draw.circle(surface, WHITE, (pivot_x, pivot_y), 10, 2)

    # upright target marker
    pygame.draw.line(surface, (60, 60, 80),
                     (pivot_x, pivot_y - rod_len - 20),
                     (pivot_x, pivot_y - rod_len + 20), 2)
    target = font_small.render("TARGET", True, (80, 80, 120))
    surface.blit(target, (pivot_x - target.get_width() // 2,
                          pivot_y - rod_len - 36))

    # ── Action arrow ──────────────────────────────────────────────────────────
    arrow_cx, arrow_cy = pivot_x, pivot_y + 80
    torque = float(action[0]) if hasattr(action, '__len__') else float(action)
    arrow_len = int(abs(torque) * 55)
    arrow_dir = 1 if torque > 0 else -1
    if arrow_len > 4:
        pygame.draw.line(surface, ORANGE,
                         (arrow_cx, arrow_cy),
                         (arrow_cx + arrow_dir * arrow_len, arrow_cy), 5)
        # arrowhead
        tip = arrow_cx + arrow_dir * arrow_len
        pts = [(tip, arrow_cy),
               (tip - arrow_dir * 12, arrow_cy - 8),
               (tip - arrow_dir * 12, arrow_cy + 8)]
        pygame.draw.polygon(surface, ORANGE, pts)

    act_label = font_small.render(
        f"Torque: {torque:+.3f}  ({'→ Right' if torque > 0 else '← Left'})",
        True, ORANGE)
    surface.blit(act_label, (arrow_cx - act_label.get_width() // 2,
                             arrow_cy + 14))

    # ── Stats panel (left) ────────────────────────────────────────────────────
    panel_x = 20
    pygame.draw.rect(surface, DARK_PANEL, (panel_x, 115, 200, 200), border_radius=8)
    pygame.draw.rect(surface, ACCENT,     (panel_x, 115, 200, 200), 1, border_radius=8)

    stats = [
        ("Step",         f"{step}",          WHITE),
        ("Angle (rad)",  f"{angle:+.3f}",    rod_color),
        ("Step Reward",  f"{reward:.2f}",    GREEN if reward > -1 else RED),
        ("Total Reward", f"{total_reward:.1f}", BLUE),
    ]
    surface.blit(font_medium.render("── Stats ──", True, ACCENT), (panel_x + 12, 120))
    for i, (lbl, val, col) in enumerate(stats):
        surface.blit(font_small.render(lbl,  True, GRAY),  (panel_x + 12, 148 + i * 36))
        surface.blit(font_medium.render(val, True, col),   (panel_x + 12, 164 + i * 36))

    # ── Angle bar ─────────────────────────────────────────────────────────────
    bar_x, bar_y, bar_w, bar_h = panel_x, 328, 200, 16
    pygame.draw.rect(surface, (50, 50, 70), (bar_x, bar_y, bar_w, bar_h), border_radius=4)
    fill = int((np.clip(angle, -np.pi, np.pi) + np.pi) / (2 * np.pi) * bar_w)
    pygame.draw.rect(surface, rod_color, (bar_x, bar_y, fill, bar_h), border_radius=4)
    surface.blit(font_small.render("Angle", True, GRAY), (bar_x, bar_y - 18))

    # ── Action history mini-chart ─────────────────────────────────────────────
    chart_x, chart_y, chart_w, chart_h = panel_x, 370, 200, 80
    pygame.draw.rect(surface, DARK_PANEL, (chart_x, chart_y, chart_w, chart_h), border_radius=6)
    pygame.draw.rect(surface, ACCENT,     (chart_x, chart_y, chart_w, chart_h), 1, border_radius=6)
    surface.blit(font_small.render("Torque history", True, GRAY), (chart_x, chart_y - 18))
    if len(action_history) > 1:
        mid_y = chart_y + chart_h // 2
        pygame.draw.line(surface, (50, 50, 70), (chart_x, mid_y), (chart_x + chart_w, mid_y), 1)
        pts = []
        for k, a in enumerate(action_history[-chart_w:]):
            px = chart_x + k
            py = int(mid_y - a * (chart_h // 2 - 4))
            pts.append((px, py))
        if len(pts) > 1:
            pygame.draw.lines(surface, ORANGE, False, pts, 2)

    # ── Reward history mini-chart ─────────────────────────────────────────────
    rchart_x, rchart_y = panel_x, 475
    pygame.draw.rect(surface, DARK_PANEL, (rchart_x, rchart_y, chart_w, chart_h), border_radius=6)
    pygame.draw.rect(surface, ACCENT,     (rchart_x, rchart_y, chart_w, chart_h), 1, border_radius=6)
    surface.blit(font_small.render("Reward history", True, GRAY), (rchart_x, rchart_y - 18))
    if len(reward_history) > 1:
        min_r = min(reward_history[-chart_w:]) - 0.1
        max_r = max(reward_history[-chart_w:]) + 0.1
        rng   = max(max_r - min_r, 0.01)
        rpts  = []
        for k, r in enumerate(reward_history[-chart_w:]):
            px = rchart_x + k
            py = int(rchart_y + chart_h - (r - min_r) / rng * (chart_h - 4))
            rpts.append((px, py))
        if len(rpts) > 1:
            pygame.draw.lines(surface, GREEN, False, rpts, 2)

    # ── Legend (right) ────────────────────────────────────────────────────────
    leg_x = WIDTH - 220
    pygame.draw.rect(surface, DARK_PANEL, (leg_x, 115, 200, 160), border_radius=8)
    pygame.draw.rect(surface, ACCENT,     (leg_x, 115, 200, 160), 1, border_radius=8)
    surface.blit(font_medium.render("── Legend ──", True, ACCENT), (leg_x + 12, 120))
    legend_items = [
        (GREEN,  "Pendulum near upright"),
        (YELLOW, "Pendulum tilted"),
        (RED,    "Pendulum far from goal"),
        (ORANGE, "Applied torque direction"),
    ]
    for i, (col, txt) in enumerate(legend_items):
        pygame.draw.circle(surface, col, (leg_x + 18, 155 + i * 28), 7)
        surface.blit(font_small.render(txt, True, GRAY), (leg_x + 32, 148 + i * 28))

    pygame.display.flip()


def run_phase(model_arg, phase_label, phase_color, steps=400):
    """Run one phase of the simulation."""
    env = gym.make(ENV_NAME)
    obs, _ = env.reset()
    total_reward = 0
    action_history = []
    reward_history = []

    for step in range(steps):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                env.close()
                return

        if model_arg is None:
            # untrained: random actions
            action = env.action_space.sample()
        else:
            action, _ = model_arg.predict(obs, deterministic=True)

        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward

        # extract angle from obs (cos_theta, sin_theta, thetadot)
        cos_th, sin_th = obs[0], obs[1]
        angle = np.arctan2(sin_th, cos_th)

        torque = float(action[0]) if hasattr(action, '__len__') else float(action)
        action_history.append(np.clip(torque / 2.0, -1, 1))
        reward_history.append(float(reward))

        draw_pendulum(screen, angle, action, float(reward), step + 1,
                      total_reward, phase_label, phase_color,
                      action_history, reward_history)
        clock.tick(30)

        if terminated or truncated:
            obs, _ = env.reset()

    env.close()
    return total_reward


# ── Phase 1: Untrained agent ──────────────────────────────────────────────────
print("Phase 1: Untrained agent (random actions)...")
run_phase(None, "PHASE 1 — UNTRAINED AGENT  (Random Actions, No Learning)", RED, steps=300)

# ── Transition screen ─────────────────────────────────────────────────────────
for _ in range(90):
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            exit()
    screen.fill(BG)
    msg1 = font_large.render("Now watch the SAC-trained agent...", True, WHITE)
    msg2 = font_medium.render("Same task. Same environment. Learned through reinforcement learning.", True, GRAY)
    msg3 = font_medium.render("150,000 training steps of trial and error.", True, ACCENT)
    screen.blit(msg1, (WIDTH // 2 - msg1.get_width() // 2, HEIGHT // 2 - 60))
    screen.blit(msg2, (WIDTH // 2 - msg2.get_width() // 2, HEIGHT // 2))
    screen.blit(msg3, (WIDTH // 2 - msg3.get_width() // 2, HEIGHT // 2 + 40))
    pygame.display.flip()
    clock.tick(30)

# ── Phase 2: Trained SAC agent ────────────────────────────────────────────────
print("Phase 2: Trained SAC agent...")
run_phase(model, "PHASE 2 — TRAINED SAC AGENT  (Learned Policy, 150k Steps)", GREEN, steps=400)

# ── End screen ────────────────────────────────────────────────────────────────
for _ in range(120):
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            exit()
    screen.fill(BG)
    msg1 = font_large.render("Simulation Complete", True, GREEN)
    msg2 = font_medium.render("The SAC agent learned to balance the pendulum", True, WHITE)
    msg3 = font_medium.render("through reinforcement learning alone — no explicit programming.", True, GRAY)
    screen.blit(msg1, (WIDTH // 2 - msg1.get_width() // 2, HEIGHT // 2 - 60))
    screen.blit(msg2, (WIDTH // 2 - msg2.get_width() // 2, HEIGHT // 2))
    screen.blit(msg3, (WIDTH // 2 - msg3.get_width() // 2, HEIGHT // 2 + 40))
    pygame.display.flip()
    clock.tick(30)

pygame.quit()
print("\nSimulation finished!")
