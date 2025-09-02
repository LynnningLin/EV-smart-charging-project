import os
import yaml
import numpy as np
import pandas as pd

from ev2gym.models.ev2gym_env import EV2Gym
from stable_baselines3 import SAC  # Or PPO, TD3, etc.
from ev2gym.rl_agent.reward import SquaredTrackingErrorReward, ProfitMax_TrPenalty_UserIncentives, EmissionAwareReward, EmissionAwareReward_Simple
from ev2gym.rl_agent.reward import profit_maximization
import torch
import json
from datetime import datetime


from ev2gym.rl_agent.state import V2G_profit_max, PublicPST, V2G_profit_max_loads, BusinessPSTwithMoreKnowledge,EmissionAwareStateWithPVandWindForecast


# ---- CONFIG ----
CONFIG_PATH = "ev2gym/example_config_files/V2GProfitPlusLoads.yaml"
MODEL_PATH = "models/mn9mb9la/model.zip"
RESULTS_CSV = "rl_eval_results.csv"
N_EPISODES = 10  # Number of evaluation episodes

# ---- 1️⃣ Load config ----
with open(CONFIG_PATH) as f:
    config = yaml.safe_load(f)

# ---- 2️⃣ Load trained model ----
model = SAC.load(MODEL_PATH)

# ---- 3️⃣ Evaluation loop ----
results = []

# Match config to state_function & reward_function
if CONFIG_PATH == "ev2gym/example_config_files/V2GProfitMax.yaml":
    state_function = V2G_profit_max
    reward_function = profit_maximization

elif CONFIG_PATH == "ev2gym/example_config_files/PublicPST.yaml":
    state_function = PublicPST
    reward_function = SquaredTrackingErrorReward

elif CONFIG_PATH == "ev2gym/example_config_files/V2GProfitPlusLoads.yaml":
    state_function = EmissionAwareStateWithPVandWindForecast
    reward_function = EmissionAwareReward_Simple

else:
    raise ValueError(f"Unknown config: {CONFIG_PATH}")


for i in range(N_EPISODES):
    print(f"\n=== Evaluation Episode {i+1}/{N_EPISODES} ===")

    # ✅ Recreate the env each episode using SAME replay file for identical fleet
    env = EV2Gym(
        config_file=CONFIG_PATH,
        state_function=state_function, 
        reward_function=reward_function,  
        verbose=False,
        # replay_save_path="replay/replay_sim_2025_07_06_098506.pkl"
    )
    
    obs, _ = env.reset()
# At each episode, get `info` just like training
    done = False
    stats = {}

    while not done:
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        if done:
            stats = info[0] if isinstance(info, list) else info  # match VecEnv style
    
    # Calculate total energy demand for the entire episode
    total_energy_demand = np.sum(
        env.port_current * env.config['charging_station']['voltage'] * env.timescale / 60 / 1000
    )




    episode_result = {
        "episode": i + 1,
        "total_ev_spawned": env.total_evs_spawned,
        "total_ev_served": stats.get("total_ev_served", 0),
        "total_profits": stats.get("total_profits", 0),
        "total_co2_emission": stats.get("total_co2_emission", 0),
        "total_energy_demand": total_energy_demand,
        "total_energy_charged": stats.get("total_energy_charged", 0),
        "total_energy_discharged": stats.get("total_energy_discharged", 0),
        "average_user_satisfaction": stats.get("average_user_satisfaction", 0),
        "power_tracker_violation": stats.get("power_tracker_violation", 0),
        "tracking_error": stats.get("tracking_error", 0),
        "energy_user_satisfaction": stats.get("energy_user_satisfaction", 0),
        "total_transformer_overload": stats.get("total_transformer_overload", 0),
        "total_wind_energy_generated": stats.get("total_wind_energy_generated", 0),
        "total_solar_energy_generated": stats.get("total_solar_energy_generated", 0),
        "average_rv_ratio": stats.get("average_rv_ratio", 0),
        "reward": stats["episode"]["r"] if "episode" in stats else 0
    }

    results.append(episode_result)
    print(episode_result)

# # ---- 4️⃣ Save results to CSV ----
# df = pd.DataFrame(results)
# df.to_csv(RESULTS_CSV, index=False)

# print(f"\n✅ Done! Results saved to {RESULTS_CSV}")
# print(df.describe())

# Convert results list to DataFrame for easy averaging
df = pd.DataFrame(results)
mean_result = df.mean(numeric_only=True).to_dict()

# Optional: include standard deviation if useful
std_result = df.std(numeric_only=True).to_dict()

# Prepare JSON output
summary = {
    "average_results": mean_result,
    "std_results": std_result,
    "n_episodes": N_EPISODES
}

# Create /results/ directory if it doesn't exist
os.makedirs("results", exist_ok=True)

# Generate a unique filename with timestamp
timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
filename = f"results/rl_eval_summary_{timestamp}.json"

# Save summary to JSON file
with open(filename, "w") as f:
    json.dump(summary, f, indent=4)

print(f"\n✅ Evaluation summary saved to {filename}")
print(json.dumps(summary, indent=2))