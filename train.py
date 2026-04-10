"""
train.py — Smart HVAC Energy Optimization via Deep RL
======================================================
Custom Gymnasium environment + PPO (Stable-Baselines3)
Trains for 50 000 timesteps and saves hvac_ppo_model.zip
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces

# Stable-Baselines3 / PyTorch are imported inside train() so `from train import HVACEnv`
# works for the dashboard without loading torch, and failures surface with a clear message.


# 1.  CONSTANTS & CONFIGURATION


COMFORT_LOW  = 21.0   # °C  – lower comfort boundary
COMFORT_HIGH = 24.0   # °C  – upper comfort boundary
ALPHA        = 0.4    # energy weight in reward
BETA         = 0.6    # discomfort weight in reward

# Energy consumed per action (kWh per step)
ENERGY_MAP = {
    0: 0.0,   # HVAC Off
    1: 1.0,   # Low Cooling
    2: 2.0,   # High Cooling
    3: 1.0,   # Low Heating
    4: 2.0,   # High Heating
}

# Temperature delta applied per action (°C per step)
DELTA_MAP = {
    0:  0.0,   # Off      – no direct effect
    1: -1.0,   # Low  Cool
    2: -2.0,   # High Cool
    3: +1.0,   # Low  Heat
    4: +2.0,   # High Heat
}

ACTION_LABELS = {
    0: "Off",
    1: "Low Cooling",
    2: "High Cooling",
    3: "Low Heating",
    4: "High Heating",
}


# 2.  CUSTOM GYMNASIUM ENVIRONMENT

class HVACEnv(gym.Env):
    """
    A single-zone HVAC simulation environment.

    Observation (Box, shape=4):
        [indoor_temp, outdoor_temp, hour_of_day, occupancy]

    Action (Discrete, 5):
        0 = Off | 1 = Low Cool | 2 = High Cool | 3 = Low Heat | 4 = High Heat

    Reward:
        R_t = -(α·E_t + β·D_t)
        where D_t = max(0, |indoor_temp − nearest_comfort_bound|) outside comfort zone
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        max_steps: int = 24,
        thermal_drift_factor: float = 0.05,
        occupancy_heat_gain: float = 0.3,
        seed: int | None = None,
    ):
        super().__init__()

        self.max_steps            = max_steps
        self.thermal_drift_factor = thermal_drift_factor
        self.occupancy_heat_gain  = occupancy_heat_gain

        # ── Observation space ──────────────────────────────────────────────
        # [indoor_temp (5–45), outdoor_temp (−10–45), hour (0–23), occupancy (0–20)]
        low  = np.array([ 5.0, -10.0,  0.0,  0.0], dtype=np.float32)
        high = np.array([45.0,  45.0, 23.0, 20.0], dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        # ── Action space ───────────────────────────────────────────────────
        self.action_space = spaces.Discrete(5)

        # Internal state (initialised in reset)
        self.indoor_temp   = 22.0
        self.outdoor_temp  = 10.0
        self.hour          = 0
        self.occupancy     = 1
        self.current_step  = 0

        self._rng = np.random.default_rng(seed)

    # ── Helpers ────────────────────────────────────────────────────────────

    def _outdoor_temperature_curve(self, hour: float, base: float = 15.0) -> float:
        """Sinusoidal daily outdoor temperature curve (°C)."""
        amplitude = 6.0
        # Coldest around 6 AM (hour=6), warmest around 15 PM (hour=15)
        return base + amplitude * np.sin(np.pi * (hour - 6) / 12)

    def _compute_discomfort(self, indoor_temp: float) -> float:
        if COMFORT_LOW <= indoor_temp <= COMFORT_HIGH:
            return 0.0
        elif indoor_temp < COMFORT_LOW:
            return COMFORT_LOW - indoor_temp
        else:
            return indoor_temp - COMFORT_HIGH

    def _get_obs(self) -> np.ndarray:
        return np.array(
            [self.indoor_temp, self.outdoor_temp, float(self.hour), float(self.occupancy)],
            dtype=np.float32,
        )

    # ── Core API ───────────────────────────────────────────────────────────

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        opts = options or {}

        # Allow external override for dashboard use
        self.outdoor_base  = opts.get("outdoor_base",  float(self._rng.uniform(5, 30)))
        self.indoor_temp   = opts.get("indoor_temp",   float(self._rng.uniform(18, 30)))
        self.occupancy     = opts.get("occupancy",     int(self._rng.integers(0, 6)))
        self.hour          = opts.get("start_hour",    0)
        self.outdoor_temp  = self._outdoor_temperature_curve(self.hour, self.outdoor_base)
        self.current_step  = 0

        return self._get_obs(), {}

    def step(self, action: int):
        assert self.action_space.contains(action), f"Invalid action: {action}"

        # 1. HVAC direct temperature effect
        hvac_delta = DELTA_MAP[action]

        # 2. Thermal drift toward outdoor temperature
        drift = self.thermal_drift_factor * (self.outdoor_temp - self.indoor_temp)

        # 3. Occupancy heat gain
        occ_heat = self.occupancy_heat_gain * (self.occupancy / 5.0)

        # 4. Update indoor temperature
        self.indoor_temp = float(
            np.clip(self.indoor_temp + hvac_delta + drift + occ_heat, 5.0, 45.0)
        )

        # 5. Advance time
        self.current_step += 1
        self.hour = (self.hour + 1) % 24
        self.outdoor_temp = self._outdoor_temperature_curve(self.hour, self.outdoor_base)

        # 6. Energy & discomfort
        energy     = ENERGY_MAP[action]
        discomfort = self._compute_discomfort(self.indoor_temp)

        # 7. Reward
        reward = -(ALPHA * energy + BETA * discomfort)

        # 8. Termination
        terminated = self.current_step >= self.max_steps
        truncated  = False

        info = {
            "energy":     energy,
            "discomfort": discomfort,
            "action_name": ACTION_LABELS[action],
        }

        return self._get_obs(), reward, terminated, truncated, info

    def render(self):
        print(
            f"Hour={self.hour:02d}  "
            f"Indoor={self.indoor_temp:.1f}°C  "
            f"Outdoor={self.outdoor_temp:.1f}°C  "
            f"Occupancy={self.occupancy}"
        )



# 3.  MAIN TRAINING SCRIPT


def train(total_timesteps: int = 50_000, model_path: str = "hvac_ppo_model"):
    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.env_checker import check_env
        from stable_baselines3.common.callbacks import EvalCallback, BaseCallback
        from stable_baselines3.common.monitor import Monitor
    except OSError as e:
        raise OSError(
            "PyTorch failed to load native DLLs (common on Windows with WinError 1114). "
            "Try: install the latest "
            "Microsoft Visual C++ Redistributable (x64), reboot, or use Python 3.11/3.12 "
            "if problems persist on a preview Python build.\n"
            f"Details: {e}"
        ) from e

    class TrainingProgressCallback(BaseCallback):
        def __init__(self, total_timesteps: int, log_interval: int = 5000):
            super().__init__()
            self.total_timesteps = total_timesteps
            self.log_interval    = log_interval

        def _on_step(self) -> bool:
            if self.n_calls % self.log_interval == 0:
                pct = 100 * self.n_calls / self.total_timesteps
                bar = "█" * int(pct // 5) + "░" * (20 - int(pct // 5))
                print(
                    f"\r  [{bar}] {pct:5.1f}%  step {self.n_calls:>6}/{self.total_timesteps}",
                    end="",
                    flush=True,
                )
            return True

    print("=" * 60)
    print("  Smart HVAC Energy Optimization — PPO Training")
    print("=" * 60)

    # ── Build & validate environment ──────────────────────────────────────
    print("\n[1/4] Creating and validating Gymnasium environment …")
    env = HVACEnv(max_steps=24)
    check_env(env, warn=True)
    env = Monitor(env, filename=None)  # wraps with episode tracking
    print("  Environment validated successfully.")

    # ── Evaluation environment ────────────────────────────────────────────
    eval_env = Monitor(HVACEnv(max_steps=24))

    # ── Build PPO model ───────────────────────────────────────────────────
    print("\n[2/4] Initialising PPO model …")
    model = PPO(
        policy            = "MlpPolicy",
        env               = env,
        learning_rate     = 3e-4,
        n_steps           = 512,           # rollout buffer size
        batch_size        = 64,
        n_epochs          = 10,
        gamma             = 0.99,
        gae_lambda        = 0.95,
        clip_range        = 0.2,
        ent_coef          = 0.01,          # encourage exploration
        vf_coef           = 0.5,
        max_grad_norm     = 0.5,
        policy_kwargs     = dict(net_arch=[128, 128]),
        verbose           = 0,             # silenced – we use our own bar
        seed              = 42,
    )
    print(" PPO model ready.")
    print(f" Policy network: {model.policy}")

    # ── Callbacks ─────────────────────────────────────────────────────────
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path = "./best_model/",
        log_path             = "./logs/",
        eval_freq            = 5000,
        n_eval_episodes      = 10,
        deterministic        = True,
        verbose              = 0,
    )
    progress_callback = TrainingProgressCallback(total_timesteps)

    # ── Train ─────────────────────────────────────────────────────────────
    print(f"\n[3/4] Training for {total_timesteps:,} timesteps …")
    model.learn(
        total_timesteps = total_timesteps,
        callback        = [eval_callback, progress_callback],
        progress_bar    = False,
    )
    print("\n  Training complete!")

    # ── Save model ────────────────────────────────────────────────────────
    print(f"\n[4/4] Saving model → {model_path}.zip …")
    model.save(model_path)
    print(f" Model saved as '{model_path}.zip'")

    # ── Quick evaluation ──────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("  Quick deterministic evaluation (1 episode, 24 steps) …")
    obs, _ = env.reset()
    total_reward, total_energy, total_discomfort = 0.0, 0.0, 0.0
    done = False
    while not done:
        act, _ = model.predict(obs, deterministic=True)
        obs, rew, terminated, truncated, info = env.step(int(act))
        total_reward     += rew
        total_energy     += info["energy"]
        total_discomfort += info["discomfort"]
        done = terminated or truncated

    print(f"  Total Reward     : {total_reward:.3f}")
    print(f"  Total Energy     : {total_energy:.1f} kWh")
    print(f"  Avg Discomfort   : {total_discomfort / 24:.3f} °C")
    print("─" * 60)
    print("\n  Run the dashboard with:  streamlit run app.py\n")

    return model


if __name__ == "__main__":
    train(total_timesteps=50_000)
