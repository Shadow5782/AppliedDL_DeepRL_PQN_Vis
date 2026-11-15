import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import yaml
from datetime import datetime
import os
import shutil
import numpy as np

# Import other components
import core.pqn as pqn
import core.dqn as dqn
import core.network as network
import core.env as env


CONFIG_PATH = "configs/PQN_config.yaml" 


# Load Config File #
####################

# Translate config file to dictionary
with open(CONFIG_PATH, "r") as config_file:
    config: dict = yaml.safe_load(config_file)

# Select device to use for training
if torch.cuda.is_available() and config["USE_CUDA"]:
    device = torch.device("cuda")
elif config["USE_CUDA"]:
    print("USE_CUDA was set to true, but CUDA is not avilable. Using CPU instead.")
    device = torch.device("cpu")
else:
    device = torch.device("cpu")

# Set random seed
if config["SEED"] != 0:
    torch.manual_seed(config["SEED"])
    np.random.seed(config["SEED"])


# Make Environment #
####################

environment = env.create_cartpole_env(config["NUM_ENVS"])
# Get shape of observation space (Will only work for CartPole Env)
num_obs = 4
num_actions = 2  # One Q-Value for every action (Even though action is encoded in one value in the env)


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
    learning_algorithm = pqn.PQN(q_network, environment, pqn_algo_config, device)
elif config["ALGORITHM"] == "DQN":
    dqn_algo_config = dqn.DQN_Hyperparams(config["TOTAL_TIMESTEPS"], config["BATCH_SIZE"], config["REPLAY_BUFFER_SIZE"], config["NUM_ENVS"], config["UPDATE_FREQUENCY"], config["NUM_WARMUP_SAMPLES"], config["TARGET_NETWORK_UPDATE_FREQUENCY"], config["TAU"], config["EPS_START"], config["EPS_FINISH"], config["EPS_DECAY"], config["GAMMA"], config["MAX_GRADIENT_NORM"], config["WRITE_PER_ENV_STATISTICS"], config["NUM_TEST_EPISODES"], config["TEST_FREQUENCY"])
    learning_algorithm = dqn.DQN(q_network, environment, dqn_algo_config, device)
else:
    raise NotImplementedError("Other algorithms are not yet implemented.")


# Prepare optimizer and Learning Rate Scheduler #
#################################################

optimizer = optim.RAdam(q_network.parameters(), config["LEARNING_RATE"])
optimizer.zero_grad()

scheduler = optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=1e-20 / config["LEARNING_RATE"], total_iters=config["TOTAL_TIMESTEPS"])


# Prepare tensorboard summary writer + Create output folders #
##############################################################

# Name of the run depends on config variable, algorithm, vectorized or not, and current time
run_name = f"{config['RUN_NAME']}_{config['ALGORITHM']}_{'VEC_' if config['NUM_ENVS'] > 1 else ''}{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"

# Create the tensorboard writer
os.makedirs(f"runs", exist_ok=True)

# Create a string for visualizing the hyperparameters
hparams_string = ["| PARAMETER | VALUE |\n"]
hparams_string.extend([f"| {key} | {value} |\n" for key, value in config.items()])

# Create the tensorboard writer and add the hyperparameter text
writer = SummaryWriter(f"runs/{run_name}")
writer.add_text(
    "Hyperparameters",
    " ".join(hparams_string)
)

# Create folder for outputs and copy config to this folder
os.makedirs(f"runs/{run_name}", exist_ok=True)
shutil.copy(CONFIG_PATH, f"runs/{run_name}/{CONFIG_PATH.split('/')[-1]}")


# Run training #
################

learning_algorithm.train(optimizer, scheduler, config["USE_TESTING"], writer)


# Save results #
################

torch.save(q_network.to("cpu").state_dict(), f"runs/{run_name}/q_network.pt")


# Close Program #
#################

environment.close()
writer.close()