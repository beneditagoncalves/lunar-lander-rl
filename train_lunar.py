import os

from stable_baselines3 import PPO, A2C, DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from envs.lunar_custom import (
    make_lunar_original,
    make_lunar_hard,
    make_lunar_hard_noisy,
)


def make_vec_env(env_maker, render_mode=None):
    """
    Recebe uma função tipo make_lunar_original
    e devolve um DummyVecEnv pronto para o SB3.
    """
    def _init():
        env = env_maker(render_mode=render_mode)
        env = Monitor(env)  # regista reward por episódio, etc.
        return env

    return DummyVecEnv([_init])


def create_model(algo_name, env, log_dir: str | None = None):
    """
    Cria um modelo SB3 (PPO, A2C ou DQN) para o ambiente dado.
    Todos os modelos são treinados em CPU (device="cpu").
    """
    common_kwargs = {
        "policy": "MlpPolicy",
        "env": env,
        "verbose": 1,
        "device": "cpu",
    }

    if algo_name == "PPO":
        return PPO(
            **common_kwargs,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            gamma=0.99,
            gae_lambda=0.95,
            ent_coef=0.01,
            tensorboard_log=log_dir,
        )

    elif algo_name == "A2C":
        return A2C(
            **common_kwargs,
            learning_rate=3e-4,
            gamma=0.99,
            tensorboard_log=log_dir,
        )

    elif algo_name == "DQN":
        return DQN(
            **common_kwargs,
            learning_rate=3e-4,
            buffer_size=50_000,
            learning_starts=1_000,
            batch_size=64,
            gamma=0.99,
            train_freq=4,
            target_update_interval=1_000,
            tensorboard_log=log_dir,
        )

    else:
        raise ValueError(f"Algoritmo desconhecido: {algo_name}")


def train_variant(
    env_name: str,
    env_maker,
    algo_name: str,
    total_timesteps: int = 300_000,
):
    """
    Treina um modelo (PPO, A2C ou DQN) numa dada variante de ambiente.
    """
    print(f"\n===== Treinar {algo_name} na variante: {env_name} =====")

    os.makedirs("models", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    # Subpastas por algoritmo, para ficar organizado
    model_dir = os.path.join("models", algo_name)
    log_dir = os.path.join("logs", algo_name)
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    env = make_vec_env(env_maker, render_mode=None)

    model = create_model(algo_name, env, log_dir=log_dir)

    model.learn(total_timesteps=total_timesteps)

    save_path = os.path.join(model_dir, f"model_{env_name}_{algo_name}")
    model.save(save_path)
    env.close()

    print(f"Modelo guardado em {save_path}.zip")


if __name__ == "__main__":
    TIMESTEPS = 300_000

    variants = {
        "original": make_lunar_original,
        "hard": make_lunar_hard,
        "hard_noisy": make_lunar_hard_noisy,
    }

    algorithms = ["PPO", "A2C", "DQN"]

    for algo in algorithms:
        for env_name, env_maker in variants.items():
            train_variant(
                env_name=env_name,
                env_maker=env_maker,
                algo_name=algo,
                total_timesteps=TIMESTEPS,
            )
