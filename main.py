"""
Run the training of PQN or DQN.

    python main.py                      # Uses the default config file in the CONFIG_PATH variable.
    python main.py --config <path>      # Select the path to the config file

All the config files are explained in the files in /configs folder. Note that there are separate config 
file layouts for PQN and DQN.
"""
import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import yaml
from datetime import datetime
import os
import shutil
import numpy as np
import time
import argparse

# Import other components
import core.pqn as pqn
import core.dqn as dqn
import core.network as network
import core.env as env
from core.data_logger import DataLogger, average_runs
from core.memory_tracker import PeakMemoryTracker

# Default Config Path
CONFIG_PATH = "configs/PQN_config_Vis.yaml" 

# Parser for cli arguments
parser = argparse.ArgumentParser()
parser.add_argument("-c", "--config", type=str, default=CONFIG_PATH, help="Config File Path")


def training_main(config_path: str):

    # Load Config File #
    ####################

    # Translate config file to dictionary
    with open(config_path, "r") as config_file:
        config: dict = yaml.safe_load(config_file)

    # Select device to use for training
    if torch.cuda.is_available() and config["USE_CUDA"]:
        device = torch.device("cuda")
    elif config["USE_CUDA"]:
        print("USE_CUDA was set to true, but CUDA is not avilable. Using CPU instead.")
        device = torch.device("cpu")
    else:
        device = torch.device("cpu")

    # Tracking list for all run names (Used if more than one run are executed)
    run_name_list = []

    # Iterate over the number of runs requested
    for run in range(config["NUM_RUNS"]):
        
        # Set random seed + If requested: Iterate seed by one if multiple runs are executed
        if config["SEED"] != 0:
            torch.manual_seed(config["SEED"] + run if config["ITERATE_SEED"] else config["SEED"])
            np.random.seed(config["SEED"] + run if config["ITERATE_SEED"] else config["SEED"])
                
        # Make Environment #
        ####################

        environment, num_obs, num_actions = env.create_cartpole_env(config["NUM_ENVS"])

        # Make Q-Network #
        ##################

        # Create Q-Network configuration
        qnet_config = network.QNet_Hyperparams(num_obs, num_actions, config["HIDDEN_SIZE"], config["NUM_LAYERS"], config["ACTIVATION"], config["LAYER_NORM"])
        # Create Q-Network
        q_network = network.QNetwork(qnet_config)
        # Move to GPU or CPU
        q_network = q_network.to(device)

        # Make DQN or PQN algorithm #
        #############################

        if config["ALGORITHM"] == "PQN":
            pqn_algo_config = pqn.PQN_Hyperparams(config["TOTAL_TIMESTEPS"], config["NUM_EPOCHS"], config["NUM_MINIBATCHES"], config["NUM_ENVS"], config["NUM_STEPS"], config["LAMBDA"], config["EPS_START"], config["EPS_FINISH"], config["EPS_DECAY"], config["GAMMA"], config["MAX_GRADIENT_NORM"], config["WRITE_PER_ENV_STATISTICS"], config["NUM_TEST_EPISODES"], config["TEST_FREQUENCY"])
            learning_algorithm = pqn.PQN(q_network, environment, pqn_algo_config, config["SEED"] if config["SEED"] != 0 else None, device)
        elif config["ALGORITHM"] == "DQN":
            dqn_algo_config = dqn.DQN_Hyperparams(config["TOTAL_TIMESTEPS"], config["BATCH_SIZE"], config["REPLAY_BUFFER_SIZE"], config["NUM_ENVS"], config["UPDATE_FREQUENCY"], config["NUM_WARMUP_SAMPLES"], config["TARGET_NETWORK_UPDATE_FREQUENCY"], config["TAU"], config["EPS_START"], config["EPS_FINISH"], config["EPS_DECAY"], config["GAMMA"], config["MAX_GRADIENT_NORM"], config["WRITE_PER_ENV_STATISTICS"], config["NUM_TEST_EPISODES"], config["TEST_FREQUENCY"])
            learning_algorithm = dqn.DQN(q_network, environment, dqn_algo_config, config["SEED"] if config["SEED"] != 0 else None, device)
        else:
            raise NotImplementedError("Other algorithms are not yet implemented.")

        # Prepare optimizer and Learning Rate Scheduler #
        #################################################

        optimizer = optim.RAdam(q_network.parameters(), config["LEARNING_RATE"])
        optimizer.zero_grad()

        # Set the learning rate scheduler based on the number of times the update function is called
        if config["ALGORITHM"] == "PQN":
            # Calcualte the number of updates for PQN
            states_per_cycle = config["NUM_ENVS"] * config["NUM_STEPS"]
            num_iterations = config["TOTAL_TIMESTEPS"] // states_per_cycle
            if config["TOTAL_TIMESTEPS"] % states_per_cycle != 0:
                num_iterations += 1     # If the number of states explored per cycle does not fit into the total number of timesteps one additional cycle is run
            num_updates = num_iterations * config["NUM_EPOCHS"] * config["NUM_MINIBATCHES"]
        elif config["ALGORITHM"] == "DQN":
            # Calcualte the number of updates for DQN
            num_updates = (config["TOTAL_TIMESTEPS"] - config["NUM_WARMUP_SAMPLES"]) // config["UPDATE_FREQUENCY"]

        # Initialize LR scheduler based on the calcualted number of updates
        scheduler = optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=1e-20 / config["LEARNING_RATE"], total_iters=num_updates)

        # Prepare tensorboard summary writer or Custom Datalogger + Create output folders #
        ###################################################################################

        # Name of the run depends on config variable, number of runs, algorithm, vectorized or not, and current time
        run_name = f"{config['RUN_NAME']}_{str(run + 1) + '_' if config['NUM_RUNS'] > 1 else ''}{config['ALGORITHM']}_{'VEC_' if config['NUM_ENVS'] > 1 else ''}{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
        run_name_list.append(run_name)

        os.makedirs(f"runs", exist_ok=True)

        # Create the tensorboard writer
        if config["LOGGER"] == "tensorboard":
            # Create a string for visualizing the hyperparameters
            hparams_string = ["PARAMETER VALUE\n"]
            hparams_string.extend([f"{key} = {value} |\n" for key, value in config.items()])

            # Create the tensorboard writer and add the hyperparameter text
            writer = SummaryWriter(f"runs/{run_name}")
            writer.add_text(
                "Hyperparameters",
                " ".join(hparams_string)
            )
        # Create the custom writer
        elif config["LOGGER"] == "disk":
            if not config["USE_TESTING"]:
                raise Exception("When using the costum datalogger, USE_TESTING must be enabled. Otherwise the web visualization will not work.")
            writer = DataLogger()
            script_start_time = time.time()
        # Use no writer
        elif config["LOGGER"] == "None":
            writer = None
        else:
            raise NotImplementedError(f"Logger {config['LOGGER']} is unkown.")

        # Create folder for outputs and copy config to this folder
        os.makedirs(f"runs/{run_name}", exist_ok=True)
        shutil.copy(config_path, f"runs/{run_name}/{config_path.split('/')[-1]}")

        # Run training #
        ################

        if config["LOGGER"] == "disk":
            with PeakMemoryTracker(device) as tracker:
                learning_algorithm.train(optimizer, scheduler, config["USE_TESTING"], writer)
        else:
            learning_algorithm.train(optimizer, scheduler, config["USE_TESTING"], writer)
        
        # Save results and Close Env #
        ##############################

        # Save checkpoint
        torch.save(q_network.to("cpu").state_dict(), f"runs/{run_name}/q_network.pt")

        # Close Environment
        environment.close()

        # Close tensorboard writer
        if config["LOGGER"] == "tensorboard":
            writer.close()
        # Finish readings of custom datalogger
        elif config["LOGGER"] == "disk":
            writer.track_total_runtime(script_start_time)
            writer.track_max_memory_consumption(tracker.peak_cpu_mb + tracker.peak_gpu_mb)
            writer.store_results(f"runs/{run_name}")

    # If the logger is the custom datalogger, average the results and store them in a separate folder
    if config["LOGGER"] == "disk":
        os.makedirs(f"vis_data/{config['RUN_NAME']}", exist_ok=True)
        average_runs("runs", run_name_list, f"vis_data/{config['RUN_NAME']}")
        shutil.copy(config_path, f"vis_data/{config['RUN_NAME']}/{config_path.split('/')[-1]}")

if __name__ == "__main__":
    # Get arguments from cli
    args = parser.parse_args()
    # Start function with config
    # training_main(args.config)

    training_main("configs/DQN_config_SingleEnvVis.yaml")
    training_main("configs/DQN_config_Vis.yaml")
    training_main("configs/PQN_config_SingleEnvVis.yaml")
    training_main("configs/PQN_config_Vis.yaml")
