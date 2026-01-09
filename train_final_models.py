import os
from typing import Dict, Callable, Any

from stable_baselines3 import PPO, A2C, DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from envs.lunar_custom import (
    make_lunar_original,
    make_lunar_hard,
    make_lunar_hard_noisy,
)

# ==========================================================
# FINAL HYPERPARAMETERS (WINNERS FROM TUNING)
# ==========================================================

PPO_FINAL_CONFIG: Dict[str, Any] = {
    "learning_rate": 1e-3,
    "n_steps": 2048,
    "batch_size": 64,
    "gamma": 0.99,
    "gae_lambda": 0.90,
    "ent_coef": 0.0,
    "clip_range": 0.2,
}

A2C_FINAL_CONFIG: Dict[str, Any] = {
    "learning_rate": 7e-4,
    "n_steps": 5,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "ent_coef": 0.0,
}

DQN_FINAL_CONFIG: Dict[str, Any] = {
    "learning_rate": 5e-4,
    "buffer_size": 100_000,
    "learning_starts": 5_000,
    "batch_size": 64,
    "gamma": 0.99,
    "train_freq": 4,
    "target_update_interval": 10_000,
}

FINAL_CONFIGS: Dict[str, Dict[str, Any]] = {
    "PPO": PPO_FINAL_CONFIG,
    "A2C": A2C_FINAL_CONFIG,
    "DQN": DQN_FINAL_CONFIG,
}

# ==========================================================
# ENVIRONMENTS
# ==========================================================

ENV_VARIANTS: Dict[str, Callable] = {
    "original": make_lunar_original,
    "hard": make_lunar_hard,
    "hard_noisy": make_lunar_hard_noisy,
}


def make_vec_env(env_maker: Callable):
    """Create a vectorized environment with Monitor."""
    def _init():
        env = env_maker(render_mode=None)
        env = Monitor(env)
        return env

    return DummyVecEnv([_init])


# ==========================================================
# TRAINING FUNCTION
# ==========================================================

def train_final_model(
    algo_name: str,
    config: Dict[str, Any],
    env_name: str,
    env_maker: Callable,
    total_timesteps: int,
):
    """Train a final model with chosen hyperparameters."""
    print("\n========================================")
    print(f"TRAINING FINAL MODEL")
    print(f"Algorithm   : {algo_name}")
    print(f"Environment : {env_name}")
    print(f"Timesteps   : {total_timesteps}")
    print("Config      :", config)
    print("========================================\n")

    model_dir = os.path.join("models", "final", algo_name)
    log_dir = os.path.join("logs", "final", algo_name)
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    env = make_vec_env(env_maker)

    ModelClass = {"PPO": PPO, "A2C": A2C, "DQN": DQN}[algo_name]

    model = ModelClass(
        "MlpPolicy",
        env,
        verbose=1,
        device="cpu",
        tensorboard_log=os.path.join(log_dir, env_name),
        **config,
    )

    model.learn(total_timesteps=total_timesteps)

    save_path = os.path.join(model_dir, f"{algo_name}_{env_name}.zip")
    model.save(save_path)
    env.close()

    print(f"[DONE] Saved final {algo_name} model to {save_path}")


# ==========================================================
# MAIN SCRIPT
# ==========================================================

if __name__ == "__main__":
    # podes ajustar se estiver muito pesado
    TIMESTEPS = 300_000

    algos = ["PPO", "A2C", "DQN"]
    env_names = ["original", "hard", "hard_noisy"]

    for algo_name in algos:
        config = FINAL_CONFIGS[algo_name]

        for env_name in env_names:
            env_maker = ENV_VARIANTS[env_name]
            train_final_model(
                algo_name=algo_name,
                config=config,
                env_name=env_name,
                env_maker=env_maker,
                total_timesteps=TIMESTEPS,
            )

    print("\n====== ALL FINAL MODELS TRAINED SUCCESSFULLY ======")
