import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import time

from dataclasses import dataclass

from gymnasium.vector import VectorEnv
from torch.utils.tensorboard import SummaryWriter

from core.network import QNetwork
from core.data_logger import DataLogger
import core.env as env


@dataclass
class PQN_Hyperparams:
    """
    Store all hyperparameters of a PQN algorithm execution.
    """
    total_timesteps: int            # Total number of steps to take in the simulation
    num_epochs: int                 # Number of epochs over one set of expolrations (In Paper: number of epochs)
    num_minibatches: int            # Number of minibatches per one epoch (In Paper: number of minibatches)
    num_envs: int                   # Number of parallel environments (In Paper: NUM_ENVs, I)
    timesteps: int                  # Number of steps to explore per environment (In Paper: NUM_STEPS, T)
    lambda_return: float            # Parameter lambda of the lambda-return (In Paper: LAMBDA)
    epsilon_start: float            # Start value of epsilon of the epsilon-greedy exploration (In Paper: EPS_START)
    epsilon_end: float              # Minimum value of epsilon of the epsilon-greedy exploration (In Paper: EPS_FINISH)
    epsilon_decay: float            # Decay rate of epsilon of the epsilon-greedy exploration (In Paper: EPS_DECAY)
    gamma: float                    # Discount factor of the return (In Paper: GAMMA)
    max_gradient_norm: float        # Maximum value of a gradient (In Paper: MAX_GRAD_NORM)
    write_per_env_statistics: bool  # If true, every environment writes its statistics to tensorboard
    num_test_episodes: int          # Number of full episodes collected during testing
    test_frequency: int             # Every test_frequency episodes a test is run


class PQN:
    """
    PQN algorithm with tensorboard or datalogger writer. Training can be started via the PQN.train()-function.
    Algorithm consists of Online-Sampling, lambda-returns, epsilon-greedy sampling, and gradient norm.

    Inputs:
    - QNetwork network: Model class of the Q-Network.
    - VectorEnv environment: Gymnasium environment.
    - PQN_Hyperparams pqn_hyperparams: Dataclass with all PQN hyperparameters.
    - int seed: Seed for the environments. Set to None if no seed should be used.
    - torch.device device: Device to use for training (CPU or CUDA).

    Outputs:
    - PQN: Class of PQN algorithm.

    Based on:
    - CleanRL Implementation: https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/pqn.py
    - Implementation from the Paper: https://github.com/mttga/purejaxql/blob/main/purejaxql/pqn_craftax
    """
    
    def __init__(self, network: QNetwork, environment: VectorEnv, pqn_hyperparams: PQN_Hyperparams, seed: int, device: torch.device):
        
        # Network, Environment
        self.network = network
        self.environment = environment

        # PQN Hyperparameters
        self.total_timesteps = pqn_hyperparams.total_timesteps
        self.num_epochs = pqn_hyperparams.num_epochs
        self.num_minibatches = pqn_hyperparams.num_minibatches
        self.num_envs = pqn_hyperparams.num_envs
        self.timesteps = pqn_hyperparams.timesteps
        self.lambda_return = pqn_hyperparams.lambda_return
        self.epsilon_start = pqn_hyperparams.epsilon_start
        self.epsilon_end = pqn_hyperparams.epsilon_end
        self.epsilon_decay = pqn_hyperparams.epsilon_decay
        self.gamma = pqn_hyperparams.gamma
        self.max_gradient_norm = pqn_hyperparams.max_gradient_norm
        self.write_per_env_statistics = pqn_hyperparams.write_per_env_statistics
        self.num_test_episodes = pqn_hyperparams.num_test_episodes
        self.test_frequency = pqn_hyperparams.test_frequency
        self.minibatch_size = (self.num_envs * self.timesteps) // self.num_minibatches

        # Other parameters
        self.current_seed = seed
        self.device = device

        # Storage Variables
        self.obs = torch.zeros((self.timesteps, self.num_envs, self.network.num_obs), device=self.device)   # Store the observations
        self.actions = torch.zeros((self.timesteps, self.num_envs), device=self.device)                     # Store the actions
        self.rewards = torch.zeros((self.timesteps, self.num_envs), device=self.device)                     # Store the rewards
        self.q_values = torch.zeros((self.timesteps, self.num_envs), device=self.device)                    # Store the q-values (Used in lambda-returns)
        self.terminations = torch.zeros((self.timesteps, self.num_envs), device=self.device)                # 1 if the env terminated in this step (truncations excluded)
        self.dones = torch.zeros((self.timesteps, self.num_envs), device=self.device)                       # Store if the environment has reached a terminal state

    def decay_epsilon(self):
        """
        Update the epsilon based on a linear schedule, starting at self.epsilon_start and ending at self.epsilon_end. 
        The self.epsilon_decay influences after how many percent of explored states the epsilon should reach the lowest value.
        """
        self.epsilon = max(self.epsilon_end, self.epsilon_start - ((self.epsilon_start - self.epsilon_end) / (self.epsilon_decay * self.total_timesteps)) * self.global_step)

    def rollout_observations(self, writer: SummaryWriter | DataLogger = None):
        """
        Explore the environment (In Parallel). Use epsilon-greedy policy (Off-Policy).

        In Paper: Algorithm 1 Line 4 - 8.

        Inputs:
        - torch.utils.tensorboard.SummaryWriter | Datalogger writer: Tensorboard writer or Custom Datalogger 
            for logging the training (If None, no outputs are written).
        """
        for env_step in range(self.timesteps):  # In Paper: Loop in Algorithm 1 Line 4 
            # Advance number of explored states (Since env.reset has already looked at the first states)
            self.global_step += self.num_envs

            # Store the explored states and terminal states
            self.obs[env_step] = self.next_obs
            self.dones[env_step] = self.next_done

            # Update epsilon for the epsilon greedy exploration
            self.decay_epsilon()
            # Write epsilon to tensorboard or datalogger if available
            if writer is not None:
                if isinstance(writer, SummaryWriter):
                    writer.add_scalar("Train/Epsilon", self.epsilon, self.global_step)
                elif isinstance(writer, DataLogger):
                    writer.track_epsilons(self.epsilon, self.global_step)

            # Get random actions
            random_actions = torch.randint(0, self.network.num_actions, (self.num_envs,), device=self.device)

            # Get Q-Values of the network (No gradients here, only exploration)
            with torch.no_grad():
                current_q_values = self.network(self.next_obs)
            # Get actions under greedy policy
            current_greedy_q_values, greedy_actions = current_q_values.max(dim=1)
            # Store the greedy q-values for lambda returns later
            self.q_values[env_step] = current_greedy_q_values

            # Epsilon-greedy policy
            explore_state = torch.rand((self.num_envs,), device=self.device) < self.epsilon
            action = torch.where(explore_state, random_actions, greedy_actions)
            # Store explored actions
            self.actions[env_step] = action

            # Execute the selected actions (Also get environment statistics via infos variable)
            next_obs, reward, terminations, truncations, infos = self.environment.step(action.to("cpu").numpy())

            # Store rewards for the action
            self.rewards[env_step] = torch.as_tensor(reward, dtype=torch.float32, device=self.device)

            # Check for terminal and truncated states
            next_done = np.logical_or(terminations, truncations)

            # Store terminated states
            self.terminations[env_step] = torch.as_tensor(terminations, dtype=torch.float32, device=self.device)

            # Temporary storage for observations and terminated and truncated states
            self.next_obs = torch.as_tensor(next_obs, dtype=torch.float32, device=self.device)
            self.next_done = torch.as_tensor(next_done, dtype=torch.float32, device=self.device)

            # If requested, write the per environment statistics to tensorboard (Episode Length and Return)
            if writer is not None and isinstance(writer, SummaryWriter):
                if self.write_per_env_statistics and "episode" in infos:
                    if self.num_envs == 1:
                        writer.add_scalar("Environment/Env0 Episodic Return", infos["episode"]["r"], self.global_step)
                        writer.add_scalar("Environment/Env0 Episodic Length", infos["episode"]["l"], self.global_step)
                    else:
                        for i in range(self.num_envs):
                            if infos["_episode"][i]:
                                writer.add_scalar(f"Environment/Env{i} Episodic Return", infos["episode"]["r"][i], self.global_step)
                                writer.add_scalar(f"Environment/Env{i} Episodic Length", infos["episode"]["l"][i], self.global_step)

    def calculate_target_values(self):
        """
        Calculate the lambda-returns recursively. These will serve as the target values for the Q-Network.

        In Paper: Algorithm 1 Line 10.
        """
        self.returns = torch.zeros_like(self.rewards, device=self.device)

        for timestep in range(self.timesteps - 1, -1, -1): # In Paper: Recursive Loop described in Section 4
            # Binary marker for terminations -> If the next state is terminal there is nothing to bootstrap -> Multiply by zero
            # (Truncations are NOT terminal states, the agent could have continued)
            marker_non_terminal_states = 1.0 - self.terminations[timestep]
            
            # Case: Next timestep has not been explored -> Return in this timestep is the greedy prediction of the network
            if timestep == self.timesteps - 1:
                # Get Q-Values for this unexplored state (Have not been collected during exploration)
                with torch.no_grad():
                    current_q_values, _ = torch.max(self.network(self.next_obs), dim=-1)
                
                # Calculate Lambda Return (No lambda here since R == Greedy Q-Value)
                self.returns[timestep] = self.rewards[timestep] + self.gamma * (current_q_values * marker_non_terminal_states)
            
            # Case: Next timestep has been explored -> Return was calculated in the previous run through this loop
            else:
                # Binary marker for episode continuation -> If the episode ended in this step, the next timestep belongs to a new episode
                # -> Do not use the return of the next timestep (lambda becomes zero, only the Q-Value of the final state is used)
                marker_episode_continues = 1.0 - self.dones[timestep + 1]
                effective_lambda = self.lambda_return * marker_episode_continues
                
                # Calculate Lambda Return
                self.returns[timestep] = self.rewards[timestep] + self.gamma * ((effective_lambda * self.returns[timestep + 1] + (1 - effective_lambda) * self.q_values[timestep + 1]) * marker_non_terminal_states)

    def train_one_episode(self, optimizer: optim.Optimizer, scheduler: optim.lr_scheduler.LRScheduler, writer: SummaryWriter | DataLogger = None):
        """
        Sample from the explored paths and perform Q-Network updates. This is one contained loop that performs 
        updates based on the fixed results of the exploration. After this function the exploration will be renewed.

        In Paper: Algorithm 1 Line 11 - 16.

        Inputs:
        - torch.optim.Optimizer optimizer: Optimizer class for training the Q-Network.
        - torch.optim.lr_scheduler.LRScheduler scheduler: Learning rate scheduler for optimizer
        - torch.utils.tensorboard.SummaryWriter | DataLogger writer: Tensorboard writer or Custom Datalogger for 
            logging the training (If None, no outputs are written).
        """
        # Flatten all observations, actions, and returns to make batching easier
        batch_obs = self.obs.reshape((-1, self.network.num_obs))
        batch_actions = self.actions.flatten()
        batch_returns =  self.returns.flatten()

        # Get a list of the indices of all (state, action, return) elements
        # Skip the ignored reset steps (Autoreset of the environment): Their action had no effect and their target is meaningless
        element_indices = np.nonzero(self.dones.flatten().cpu().numpy() == 0)[0]

        for epoch in range(self.num_epochs):  # In Paper: Loop in Algorithm 1 Line 11
            # Shuffle the list of indices to get a random selection
            np.random.shuffle(element_indices)
            
            for minibatch_index in range(self.num_minibatches):  # In Paper: Loop in Algorithm 1 Line 12
                # Select the indices of the batch of elements 
                minibatch_indices = element_indices[minibatch_index * self.minibatch_size:(minibatch_index + 1) * self.minibatch_size]

                # Fewer valid elements than num_envs * timesteps, since ghost steps from truncated episodes are removed -> the last minibatches can be empty
                if len(minibatch_indices) == 0:
                    print("Last minibatch was skipped.")
                    continue

                # Forward pass through Q-Network
                predicted_q_values: torch.Tensor = self.network(batch_obs[minibatch_indices])

                # Only select the Q-values to the actions we have explored in this state
                predicted_q_values_to_actions = predicted_q_values.gather(1, batch_actions[minibatch_indices].unsqueeze(-1).long()).squeeze(-1)

                # Calculate the Loss (Mean Squared Error)
                loss = F.mse_loss(batch_returns[minibatch_indices], predicted_q_values_to_actions)

                # Calculate the gradients (Backward Pass)
                loss.backward()

                # Apply gradient norm
                nn.utils.clip_grad_norm_(self.network.parameters(), self.max_gradient_norm)

                # Update parameters
                optimizer.step()
                # Learning rate scheduler update
                scheduler.step()

                # Remove the gradients for next update
                optimizer.zero_grad()

                # If requested, track the number of updates
                if isinstance(writer, DataLogger):
                    writer.track_number_of_updates()

        # If requested, write last loss, last mean Q-values, and steps per second to tensorboard or datalogger
        if writer is not None:
            self.full_runtime += (time.time() - self.start_time)
            if isinstance(writer, SummaryWriter):
                writer.add_scalar("Train/Loss", loss.item(), self.global_step)
                writer.add_scalar("Train/Mean Q Values", predicted_q_values_to_actions.mean().item(), self.global_step)
                writer.add_scalar("Train/Steps per Second", self.global_step / self.full_runtime, self.global_step)
            elif isinstance(writer, DataLogger):
                writer.track_mean_loss(loss.item(), self.global_step)
                writer.track_mean_q_values(predicted_q_values_to_actions.mean().item(), self.global_step)
                writer.track_states_per_second(self.global_step / self.full_runtime, self.global_step)
            

    def test_model(self, writer: SummaryWriter | DataLogger = None):
        """
        Test how a greedy agent would perform with the current Q-Network. Does self.num_test_episodes episodes and
        logs the returns and episode lengths. Results are either send to tensorboard, datalogger, or printed to console.

        Inputs:
        - torch.utils.tensorboard.SummaryWriter | DataLogger writer: Tensorboard writer or Custom Datalogger for 
            logging the training (If None, outputs are written to console).
        """
        # Set network into evaluation mode
        self.network.eval()

        # How often each env must run
        test_quota = np.full(self.num_envs, self.num_test_episodes // self.num_envs)
        # Fill up remaining quota from the whole number division
        test_quota[: self.num_test_episodes % self.num_envs] += 1

        # Stores how often each environment finished
        test_done = np.zeros(self.num_envs, dtype=np.int64)

        # Lists to store each return and episode length
        returns, lengths = [], []

        # Prepare a new enviornment to run testing in (Don't disturb the training environment)
        test_environment, _, _ = env.create_cartpole_env(self.num_envs)
        test_obs, _ = test_environment.reset(seed=self.current_seed)

        # Loop until quota is reached
        while (test_done < test_quota).any():
            # Turn observation into tensor for inference
            test_obs = torch.as_tensor(test_obs, device=self.device)

            # Run inference without gradient calculation
            with torch.no_grad():
                test_actions = torch.argmax(self.network(test_obs), dim=1)

            # Next step in environment + Get info if episodes have finished
            test_obs, _, _, _, infos = test_environment.step(test_actions.cpu().numpy())

            # Depending on the number of environments, the info structure is different
            if self.num_envs == 1:
                if "episode" in infos:
                    returns.extend(infos["episode"]["r"])
                    lengths.extend(infos["episode"]["l"])
                    test_done[0] += 1
            else:
                if "_episode" in infos:
                    done = infos["_episode"] & (test_done < test_quota)
                    returns.extend(infos["episode"]["r"][done])
                    lengths.extend(infos["episode"]["l"][done])
                    test_done += done

        returns, lengths = np.asarray(returns), np.asarray(lengths)

        # If requested, write test results to tensorboard or datalogger
        if writer is not None:
            if isinstance(writer, SummaryWriter):
                writer.add_scalar("Test/Mean Episodic Return", returns.mean(), self.global_step)
                writer.add_scalar("Test/Std Episodic Return", returns.std(), self.global_step)
                writer.add_scalar("Test/Mean Episodic Length", lengths.mean(), self.global_step)
                writer.add_scalar("Test/Num Test Episodes", len(returns), self.global_step)
            elif isinstance(writer, DataLogger):
                writer.track_test_mean_episode_length(lengths.mean(), self.global_step)
                writer.track_test_mean_episode_return(returns.mean(), self.global_step)
        else:
            print(f"Test: Mean Episodic Return {returns.mean()},\n Std Episodic Return {returns.std()},\n Mean Episodic Length {lengths.mean()},\n Num Test Episodes {len(returns)}")

        # Close test environment
        test_environment.close()

        # Set network back in train mode to prepare for next exploration iteration
        self.network.train()
    
    def train(self, optimizer: optim.Optimizer, scheduler: optim.lr_scheduler.LRScheduler, test_model: bool = True, writer: SummaryWriter | DataLogger = None):
        """
        Train the Q-Network with PQN until self.total_timesteps states have been explored in the environment(s).

        In Paper: Algorithm 1 Line 1 - 3, 9, and 17 - 18.
        (The other parts of the algorithm are handled by the functions above).

        Inputs:
        - torch.optim.Optimizer optimizer: Optimizer class for training the Q-Network.
        - torch.optim.lr_scheduler.LRScheduler scheduler: Learning rate scheduler for optimizer
        - bool test_model: If true, after every episode the model is tested.
        - torch.utils.tensorboard.SummaryWriter | Datalogger writer: Tensorboard writer or Custom Datalogger 
            for logging the training (If None, no outputs are written).
        """

        # Reset the environment (Set seed for reproducability)
        next_obs, _ = self.environment.reset(seed=self.current_seed)

        # Running Variables
        self.global_step = 0  # Number of steps taken in the simulation
        self.episode = 1  # Current Episode Counter
        self.epsilon = self.epsilon_start
        # Temporary storage for observations and terminal states
        self.next_obs = torch.as_tensor(next_obs, device=self.device)
        self.next_done = torch.zeros(self.num_envs, device=self.device)

        # Counter variables for measuring steps per second, if writer is used
        if writer is not None:
            self.full_runtime = 0

        while self.global_step < self.total_timesteps:  # In Paper: Loop in Algorithm 1 Line 3
            print(f"Episode: {self.episode}")
            
            # Counter variables for measuring steps per second, if writer is used
            if writer is not None:
                self.start_time = time.time()

            # Explore environment(s)
            self.rollout_observations(writer)

            # Calculte lambda returns
            self.calculate_target_values()

            # Train the Q-Network
            self.train_one_episode(optimizer, scheduler, writer)

            # If requested, test the model
            if test_model:
                # Only run the test every self.test_frequency episode
                if self.episode % self.test_frequency == 0:
                    self.test_model(writer)

            self.episode += 1
