"""
This script is used to evaluate the performance of the ev2gym environment.
"""
from ev2gym.models.ev2gym_env import EV2Gym
from ev2gym.baselines.gurobi_models.tracking_error import PowerTrackingErrorrMin
from ev2gym.baselines.gurobi_models.profit_max import V2GProfitMaxOracleGB
from ev2gym.baselines.mpc.ocmf_mpc import OCMF_V2G, OCMF_G2V
from ev2gym.baselines.mpc.eMPC import eMPC_V2G, eMPC_G2V

from ev2gym.baselines.mpc.eMPC_v2 import eMPC_V2G_v2, eMPC_G2V_v2
from ev2gym.baselines.mpc.eMPC_v3 import eMPC_V2G_v3, eMPC_G2V_v3

from ev2gym.baselines.mpc.V2GProfitMax import V2GProfitMaxOracle

from ev2gym.baselines.heuristics import (
    FixedScheduleBaseline,
    RoundRobin,
    ChargeAsFastAsPossible,
    ChargeAsLateAsPossible,
    ChargeAsFastAsPossibleToDesiredCapacity,
    ChargeAsFastAsPossibleWithPowerLimit,
)

import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
import gymnasium as gym
import json
import datetime
import numpy as np


def eval():
    """
    Runs an evaluation of the ev2gym environment.
    """

    save_plots = True

    # Use your scenario
    config_file = "ev2gym/example_config_files/V2GProfitPlusLoads.yaml"

    env = EV2Gym(
        config_file=config_file,
        verbose=False,
        save_replay=False,
        save_plots=save_plots,
        # load_from_replay_path='replay/replay_sim_2025_07_24_354177.pkl'
    )

    new_replay_path = f"replay/replay_{env.sim_name}.pkl"

    state, _ = env.reset()
    print(f"Simulation length = {env.simulation_length} steps")

    ev_profiles = env.EVs_profiles
    max_time_of_stay = max([ev.time_of_departure - ev.time_of_arrival for ev in ev_profiles])
    min_time_of_stay = min([ev.time_of_departure - ev.time_of_arrival for ev in ev_profiles])

    print(f'Number of EVs: {len(ev_profiles)}')
    print(f'Max time of stay: {max_time_of_stay}')
    print(f'Min time of stay: {min_time_of_stay}')
    
    # Pick your CO₂-minimizing agent
    # exit()
    # agent = OCMF_V2G(env, control_horizon=30, verbose=True)
    # agent = OCMF_G2V(env, control_horizon=25, verbose=True)
    # agent = eMPC_V2G(env, control_horizon=15, verbose=False)
    # agent = V2GProfitMaxOracle(env,verbose=True)
    # agent = PowerTrackingErrorrMin(new_replay_path)
    # agent = eMPC_G2V(env, control_horizon=15, verbose=False)
    # agent = eMPC_V2G_v2(env, control_horizon=10, verbose=False)
    # agent = eMPC_G2V_v2(env, control_horizon=15, verbose=False)
    # agent = eMPC_G2V_v3(env, control_horizon=15, verbose=False) 
    # agent = eMPC_V2G_v3(env, control_horizon=10, verbose=False)       
    # agent = RoundRobin(env, verbose=False)
    # agent = ChargeAsLateAsPossible(verbose=False)
    agent = ChargeAsFastAsPossible()
    # agent = ChargeAsFastAsPossibleToDesiredCapacity()
    rewards = []
    total_co2_emission_g = 0  # store in grams for clarity

    for t in range(env.simulation_length):
        actions = agent.get_action(env)
        new_state, reward, done, truncated, stats = env.step(actions)

        # ✅ Correct CO₂ tracking: sum true per-port emissions
        co2_this_step_g = 0

        for port in range(env.number_of_ports):
            for cs_id in range(env.cs):
                co2_kg = env.port_co2_emission[port, cs_id, t]  # already grid-only!
                if co2_kg > 0:
                    co2_g = co2_kg * 1000
                    co2_this_step_g += co2_g
                    print(f"  Port {port} @ Station {cs_id}: {co2_g:.2f} g")

        total_co2_emission_g += co2_this_step_g

        print(f"Step {t+1}: ✅ Total CO₂ this step: {co2_this_step_g:.2f} g")
        print(f"Step {t+1}: ⚡ Cumulative CO₂ so far: {total_co2_emission_g:.2f} g")

        rewards.append(reward)
        stats['total_co2_emission_g'] = total_co2_emission_g

        if done:
            print(stats)
            print(f'End of simulation at step {env.current_step}')
            break

    print(f"✅ Final Total CO₂ Emissions for this simulation: {total_co2_emission_g:.2f} g")

    # OPTIONAL: Save results, plots, or replay here if needed


        # === Prepare result dictionary
    if env.stats is None:
        from ev2gym.utilities.utils import get_statistics
        final_stats = get_statistics(env)
    else:
        final_stats = env.stats

    # Add your custom total CO₂ emission (g)
    final_stats["total_co2_emission"] = total_co2_emission_g / 1000  # save as kg for consistency
    final_stats["total_co2_emission_g"] = total_co2_emission_g       # also save in grams
    final_stats["total_reward"] = float(np.sum(rewards))

    # === JSON save helper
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

    # === Save stats to file
    agent_name = agent.__class__.__name__
    timestamp = datetime.datetime.now().strftime("%Y_%m_%d_%H%M%S")
    output_dir = f"./results/single_eval_{timestamp}_{agent_name}"
    os.makedirs(output_dir, exist_ok=True)

    save_path = os.path.join(output_dir, f"{agent_name}_stats.json")
    with open(save_path, "w") as f:
        json.dump(final_stats, f, indent=2, default=convert_np)

    print(f"\n📄 Detailed stats saved to: {save_path}")



if __name__ == "__main__":
    # while True:
        eval()    

