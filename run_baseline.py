import os
import glob
import yaml
import datetime
import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym
import json
from ev2gym. utilities.utils import get_statistics

from ev2gym.models.ev2gym_env import EV2Gym
from ev2gym.rl_agent.reward import (
    SquaredTrackingErrorReward,
    ProfitMax_TrPenalty_UserIncentives,
    profit_maximization,
)
from ev2gym.rl_agent.state import V2G_profit_max, PublicPST, V2G_profit_max_loads

from ev2gym.baselines.heuristics import (
    FixedScheduleBaseline,
    RoundRobin,
    ChargeAsFastAsPossible,
    ChargeAsLateAsPossible,
    ChargeAsFastAsPossibleToDesiredCapacity,
    ChargeAsFastAsPossibleWithPowerLimit,
)

from ev2gym.visuals.plots import ev_city_plot

# === Config ===
config_file = "ev2gym/example_config_files/V2GProfitPlusLoads.yaml"
config = yaml.safe_load(open(config_file, "r"))
start_hour = config["hour"]
SEED = 123

if config_file.endswith("V2GProfitMax.yaml"):
    reward_function = profit_maximization
    state_function = V2G_profit_max
elif config_file.endswith("PublicPST.yaml"):
    reward_function = SquaredTrackingErrorReward
    state_function = PublicPST
else:
    reward_function = ProfitMax_TrPenalty_UserIncentives
    state_function = V2G_profit_max_loads

# === Agents ===
agent_constructors = {
    "FixedScheduleBaseline": lambda env: FixedScheduleBaseline(
    start_hour=10,
    timescale=15,
    sim_start_hour=config["hour"],
    verbose=False
    ),
    "RoundRobin": lambda env: RoundRobin(env, verbose=False),
    "ChargeAsFastAsPossible": lambda env: ChargeAsFastAsPossible(),
    "ChargeAsLateAsPossible": lambda env: ChargeAsLateAsPossible(verbose=False),
    "ChargeAsFastAsPossibleToDesiredCapacity": lambda env: ChargeAsFastAsPossibleToDesiredCapacity(),
    "ChargeAsFastAsPossibleWithPowerLimit": lambda env: ChargeAsFastAsPossibleWithPowerLimit(env, power_limit=150),
}

# === Output Directory ===
timestamp = datetime.datetime.now().strftime("%Y_%m_%d_%H%M%S")
base_results_dir = f"./results/baseline_eval_{timestamp}/"
os.makedirs(base_results_dir, exist_ok=True)

agent_co2_data = {}


# === Run all agents ===
for agent_name, constructor in agent_constructors.items():
    print(f"\n🔧 Running agent: {agent_name}")
    agent_co2_data[agent_name] = {}

    env = EV2Gym(
        config_file=config_file,
        verbose=False,
        save_plots=True,
        generate_rnd_game=True,
        # load_from_replay_path='replay/replay_sim_2025_07_24_354177.pkl', 
        reward_function=reward_function,
        state_function=state_function,
        extra_sim_name=agent_name + "_",
        seed=SEED
    )
    state, _ = env.reset()

    # Customize desired capacity for each EV profile
    for ev in env.EVs_profiles:
        # Option 1: Fixed 85% of battery capacity
        ev.desired_capacity = ev.battery_capacity * 0.85

        # Option 2 (optional): Add randomness
        # ev.desired_capacity = ev.battery_capacity * np.random.uniform(0.6, 0.9)

        # Debug log (optional)
        if env.verbose:
            print(f"EV {ev.id}: battery={ev.battery_capacity:.2f} kWh, desired={ev.desired_capacity:.2f} kWh")

    agent = constructor(env)

    rewards = []
    while not env.done:
        actions = agent.get_action(env)  
        state, reward, done, _, stats = env.step(actions)
        rewards.append(reward)
    
    if env.stats is None:
        final_stats = get_statistics(env)
    else:
        final_stats = env.stats

    agent_co2_data[agent_name].update(final_stats)

    
    total_energy_kWh = np.sum(env.port_current * env.config['charging_station']['voltage'] * env.timescale / 60 / 1000)
    print(f"🔍 {agent_name} - Total energy demand (kWh): {total_energy_kWh:.2f}")

    # === CO₂ Emission Calculations ===
    total_co2_grams = np.sum(env.port_co2_emission) * 1000  # kg to g
    co2_trend_grams = np.sum(env.port_co2_emission, axis=(0, 1)) * 1000  # per timestep

    agent_co2_data[agent_name]["total"] = total_co2_grams
    agent_co2_data[agent_name]["trend"] = co2_trend_grams


    print(f"✅ Finished {agent_name}")
    print(f"   Total Reward: {sum(rewards):.2f}")
    print(f"   Total CO₂ Emission: {total_co2_grams:.2f} g")

    # === Save plots
    ev_city_plot(env)

    # === Move plots into per-agent folder
    matching_folders = glob.glob(f"results/{agent_name}_*")
    if matching_folders:
        latest_folder = sorted(matching_folders)[-1]
        agent_result_dir = os.path.join(base_results_dir, agent_name)
        os.makedirs(agent_result_dir, exist_ok=True)
        os.system(f"mv {latest_folder}/* {agent_result_dir}/")
        os.system(f"rm -r {latest_folder}")
        print(f"🖼️  Plots saved to: {agent_result_dir}")
    else:
        print(f"⚠️  No plot folder found for {agent_name}")

for agent, data in agent_co2_data.items():
    print(f"\n=== Stats for {agent} ===")
    print(f"  Total CO₂: {data['total']:.2f} g")
    print(f"  Reward: {data['total_reward']:.2f}")
    print(f"  Solar SC Ratio: {data['solar_self_consumption_ratio']:.3f}")
    print(f"  Wind SC Ratio: {data['wind_self_consumption_ratio']:.3f}")
    print(f"  Avg RV Ratio: {data['average_rv_ratio']:.3f}")


label_map = {
    "FixedScheduleBaseline": "Fixed",
    "RoundRobin": "RR",
    "ChargeAsFastAsPossible": "Fast",
    "ChargeAsLateAsPossible": "Late",
    "ChargeAsFastAsPossibleToDesiredCapacity": "Fast→Target",
    "ChargeAsFastAsPossibleWithPowerLimit": "Fast&Limit"
}

morandi_colors = {
    "FixedScheduleBaseline": "#A39CB6",  # soft Morandi purple
    "RoundRobin": "#D6A77A",
    "ChargeAsFastAsPossible": "#A7C5BD",
    "ChargeAsLateAsPossible": "#E18D96",
    "ChargeAsFastAsPossibleToDesiredCapacity": "#E9AFA3",
    "ChargeAsFastAsPossibleWithPowerLimit": "#948C75"
}


# === Bar Plot: Total CO₂ Emissions per Method ===
plt.figure(figsize=(10, 6))
methods = list(agent_co2_data.keys())
totals = [agent_co2_data[m]["total"] for m in methods]
colors = [morandi_colors[m] for m in methods]
labels = [label_map[m] for m in methods]

plt.bar(labels, totals, color=colors)
plt.ylabel("Total CO₂ Emission (g)")
plt.title("Total CO₂ Emission per Baseline Method")
plt.tight_layout()
plt.savefig(os.path.join(base_results_dir, "total_co2_bar.png"))
plt.close()



# === Line Plot: CO₂ Emissions over Time per Method ===
plt.figure(figsize=(12, 6))
num_timesteps = len(next(iter(agent_co2_data.values()))["trend"])
start_hour = config["hour"]
start_minute = config["minute"]
delta_minutes = 15

time_labels = []
for i in range(num_timesteps):
    total_minutes = start_hour * 60 + start_minute + i * delta_minutes
    hour = (total_minutes // 60) % 24
    minute = total_minutes % 60
    time_labels.append(f"{hour:02d}:{minute:02d}")

tick_interval = 8

for method, data in agent_co2_data.items():
    plt.plot(data["trend"], label=None, color=morandi_colors[method])  # No label
    # Commented out label annotation:
    # plt.text(num_timesteps - 1, data["trend"][-1], label_map[method], ...)

plt.xticks(ticks=range(0, num_timesteps, tick_interval),
           labels=[time_labels[i] for i in range(0, num_timesteps, tick_interval)],
           rotation=0)

plt.xlabel("Time of Day")
plt.ylabel("CO₂ Emission (g)")
plt.title("CO₂ Emission Over Time Across Methods")
plt.tight_layout()
plt.savefig(os.path.join(base_results_dir, "co2_trend_plot.png"))
plt.close()

def convert_np(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (datetime.date, datetime.datetime)):
        return obj.isoformat()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


# === Save total CO₂ emissions to JSON ===
co2_summary = {agent: data["total"] for agent, data in agent_co2_data.items()}
json_path = os.path.join(base_results_dir, "co2_summary.json")
with open(json_path, "w") as f:
    json.dump(co2_summary, f, indent=4)

# ✅ Save all detailed stats (including reward, SC ratios, etc.)
full_stats_path = os.path.join(base_results_dir, "full_baseline_stats.json")
with open(full_stats_path, "w") as f:
    json.dump(agent_co2_data, f, indent=2, default=convert_np)


print(f"📄 CO₂ summary saved to {json_path}")
print(f"📄 Full stats saved to {full_stats_path}")
print(f"\n📊 Summary plots saved to {base_results_dir}")
print(f"🎉 All baseline agents evaluated successfully.")

