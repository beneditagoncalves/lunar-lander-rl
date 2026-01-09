import os
from typing import Callable, Dict, List

import numpy as np
import pandas as pd
from stable_baselines3 import PPO, A2C, DQN

from envs.lunar_custom import (
    make_lunar_original,
    make_lunar_hard,
    make_lunar_hard_noisy,
)


# ================================
# Escolher algoritmo automaticamente
# ================================
def load_model(algo: str, model_path: str):
    if algo == "PPO":
        return PPO.load(model_path)
    elif algo == "A2C":
        return A2C.load(model_path)
    elif algo == "DQN":
        return DQN.load(model_path)
    else:
        raise ValueError(f"Algoritmo desconhecido: {algo}")


# ================================
# Função de avaliação
# ================================
def evaluate_model(
    env_name: str,
    algo: str,
    model_path: str,
    env_maker: Callable,
    n_episodes: int = 1000,
    render: bool = False,
) -> List[Dict]:
    """
    Avalia um modelo RL num ambiente (original/hard/hard_noisy).
    Funciona para PPO, A2C e DQN.
    """

    assert os.path.exists(model_path), f"Modelo não encontrado: {model_path}"

    print(f"\n===== Avaliar {algo} no ambiente '{env_name}' =====")
    print(f"Modelo: {model_path}")

    render_mode = "human" if render else None
    env = env_maker(render_mode=render_mode)
    model = load_model(algo, model_path)

    results = []

    for ep in range(1, n_episodes + 1):
        obs, info = env.reset()
        done = truncated = False
        ep_reward = 0.0
        ep_len = 0

        while not (done or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            ep_reward += reward
            ep_len += 1

        print(f"[{algo} | {env_name}] Ep {ep:02d} | reward = {ep_reward:.2f} | len = {ep_len}")

        results.append(
            {
                "algorithm": algo,
                "env_name": env_name,
                "episode": ep,
                "ep_reward": ep_reward,
                "ep_len": ep_len,
            }
        )

    env.close()
    return results


# ================================
# Main
# ================================
if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)

    # Ambientes
    variants = {
        "original": make_lunar_original,
        "hard": make_lunar_hard,
        "hard_noisy": make_lunar_hard_noisy,
    }

    # Algoritmos
    algorithms = ["PPO", "A2C", "DQN"]

    N_EPISODES = 1000

    all_results: List[Dict] = []

    # Loop total
    for algo in algorithms:
        for env_name, env_maker in variants.items():

            model_path = f"models/{algo}/model_{env_name}_{algo}.zip"

            variant_results = evaluate_model(
                env_name=env_name,
                algo=algo,
                model_path=model_path,
                env_maker=env_maker,
                n_episodes=N_EPISODES,
                render=False,
            )
            all_results.extend(variant_results)

    # Converter para DataFrame
    df = pd.DataFrame(all_results)

    # Guardar resultados por episódio
    episodes_csv_path = os.path.join("results", "eval_all_algorithms_episodes.csv")
    df.to_csv(episodes_csv_path, index=False)
    print(f"\nResultados por episódio guardados em: {episodes_csv_path}")

    # Resumo por algoritmo + ambiente
    summary = (
        df.groupby(["algorithm", "env_name"])
        .agg(
            mean_reward=("ep_reward", "mean"),
            std_reward=("ep_reward", "std"),
            mean_ep_len=("ep_len", "mean"),
            std_ep_len=("ep_len", "std"),
        )
        .reset_index()
    )

    summary_csv_path = os.path.join("results", "eval_all_algorithms_summary.csv")
    summary.to_csv(summary_csv_path, index=False)

    print(f"Resumo guardado em: {summary_csv_path}\n")

    print("Resumo:")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:7.2f}"))
