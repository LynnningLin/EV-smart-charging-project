import argparse
import torch
import numpy as np
from stable_baselines3 import SAC, PPO, TD3
from ev2gym.models.ev2gym_env import EV2Gym

def evaluate(config_path, model_path, algo, seed=0, n_episodes=1):
    # Create the environment
    env = EV2Gym(config_path, seed=seed)

    # Load the model
    if algo == "SAC":
        model = SAC.load(model_path)
    elif algo == "PPO":
        model = PPO.load(model_path)
    elif algo == "TD3":
        model = TD3.load(model_path)
    else:
        raise ValueError(f"Unsupported algorithm: {algo}")

    obs = env.reset()
    done = False
    total_reward = 0
    total_timesteps = 0

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, _, info = env.step(action)
        total_reward += reward
        total_timesteps += 1

    print(f"Total reward: {total_reward}, Total timesteps: {total_timesteps}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--algo", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    evaluate(args.config, args.model, args.algo, args.seed)
