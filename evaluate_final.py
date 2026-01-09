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
# 1) Map algo / env -> makers / classes
# ================================

ALGO_CLASSES = {
    "PPO": PPO,
    "A2C": A2C,
    "DQN": DQN,
}

ENV_VARIANTS: Dict[str, Callable] = {
    "original": make_lunar_original,
    "hard": make_lunar_hard,
    "hard_noisy": make_lunar_hard_noisy,
}


def evaluate_model(
    algo_name: str,
    env_name: str,
    model_path: str,
    n_episodes: int = 1000,
    render: bool = False,
) -> List[Dict]:
    """
    Avalia um modelo final num dado ambiente.

    Retorna uma lista de dicts com:
      - algo_name
      - env_name
      - episode
      - ep_reward
      - ep_len
    """
    assert algo_name in ALGO_CLASSES, f"Algoritmo desconhecido: {algo_name}"
    assert env_name in ENV_VARIANTS, f"Ambiente desconhecido: {env_name}"
    assert os.path.exists(model_path), f"Modelo não encontrado: {model_path}"

    print(f"\n===== Avaliar modelo final: {algo_name} | env = {env_name} =====")
    print(f"  Modelo: {model_path}")

    ModelClass = ALGO_CLASSES[algo_name]
    env_maker = ENV_VARIANTS[env_name]

    render_mode = "human" if render else None
    env = env_maker(render_mode=render_mode)
    model = ModelClass.load(model_path)

    results: List[Dict] = []

    for ep in range(1, n_episodes + 1):
        obs, info = env.reset()
        done, truncated = False, False
        ep_reward = 0.0
        ep_len = 0

        while not (done or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            ep_reward += reward
            ep_len += 1

        print(f"  [{algo_name}-{env_name}] Episódio {ep:02d} | reward = {ep_reward:7.2f} | len = {ep_len}")

        results.append(
            {
                "algo_name": algo_name,
                "env_name": env_name,
                "episode": ep,
                "ep_reward": ep_reward,
                "ep_len": ep_len,
            }
        )

    env.close()
    return results


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)

    ALGOS = ["PPO", "A2C", "DQN"]
    ENVS = ["original", "hard", "hard_noisy"]

    N_EPISODES = 1000
    RENDER = False  # põe True se quiseres ver um deles a jogar

    all_results: List[Dict] = []

    for algo_name in ALGOS:
        for env_name in ENVS:
            model_path = os.path.join(
                "models", "final", algo_name, f"{algo_name}_{env_name}.zip"
            )
            if not os.path.exists(model_path):
                print(f"[Aviso] Modelo não encontrado, ignorar: {model_path}")
                continue

            variant_results = evaluate_model(
                algo_name=algo_name,
                env_name=env_name,
                model_path=model_path,
                n_episodes=N_EPISODES,
                render=RENDER,
            )
            all_results.extend(variant_results)

    # Converter para DataFrame
    if not all_results:
        print("\n[NENHUM RESULTADO] Não foram avaliados modelos. Verifica a pasta models/final/.")
        raise SystemExit(0)

    df = pd.DataFrame(all_results)

    # Guardar resultados por episódio
    episodes_csv_path = os.path.join("results", "eval_final_episodes.csv")
    df.to_csv(episodes_csv_path, index=False)
    print(f"\nResultados por episódio guardados em: {episodes_csv_path}")

    # Resumo por (algo, env)
    summary = (
        df.groupby(["algo_name", "env_name"])
        .agg(
            mean_reward=("ep_reward", "mean"),
            std_reward=("ep_reward", "std"),
            mean_ep_len=("ep_len", "mean"),
            std_ep_len=("ep_len", "std"),
        )
        .reset_index()
    )

    summary_csv_path = os.path.join("results", "eval_final_summary.csv")
    summary.to_csv(summary_csv_path, index=False)
    print(f"Resumo por algoritmo/ambiente guardado em: {summary_csv_path}\n")

    print("Resumo final:")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:7.2f}"))
