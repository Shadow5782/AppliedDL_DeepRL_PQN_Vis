import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

from dataclasses import dataclass

from gymnasium.core import Env
from gymnasium.vector import VectorEnv

@dataclass
class PQN_Hyperparams:
    """
    Store all hyperparameters of a PQN algorithm execution
    """
    total_timesteps: int        # Total number of steps to take in the simulation
    num_epochs: int             # Number of epochs over one set of expolrations (In Paper: number of epochs)
    num_minibatches: int        # Number of minibatches per one epoch (In Paper: number of minibatches)
    num_envs: int               # Number of parallel environments (In Paper: NUM_ENVs, I)
    timesteps: int              # Number of steps to explore per environment (In Paper: NUM_STEPS, T)
    lambda_return: float        # Parameter lambda of the lambda-return (In Paper: LAMBDA)
    epsilon_start: float        # Start value of epsilon of the epsilon-greedy exploration (In Paper: EPS_START)
    epsilon_end: float          # Minimum value of epsilon of the epsilon-greedy exploration (In Paper: EPS_FINISH)
    epsilon_decay: float        # Decay rate of epsilon of the epsilon-greedy exploration (In Paper: EPS_DECAY)


class PQN:
    def __init__(self, network: nn.Module, envirnonment: Env | VectorEnv, pqn_hyperparams: PQN_Hyperparams, device: torch.device):
        """
        
        """

        # Network, Environment, Environment Info
        self.network = network
        self.environment = envirnonment
        

        # PQN Hyperparameters
        self.num_envs = pqn_hyperparams.num_envs
        self.timesteps = pqn_hyperparams.timesteps
        self.lambda_return = pqn_hyperparams.lambda_return
        self.epsilon_start = pqn_hyperparams.epsilon_start
        self.epsilon_end = pqn_hyperparams.epsilon_end
        self.epsilon_decay = pqn_hyperparams.epsilon_decay

        # Other parameters
        self.device = device


        self.global_step = 0


    def rollout_observations(self):
        pass

    def calculate_error(self):
        pass

    def train(self, optimizer: optim.Optimizer, writer: SummaryWriter):
        pass