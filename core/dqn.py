import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import time

from dataclasses import dataclass

from gymnasium.vector import VectorEnv
from torch.utils.tensorboard import SummaryWriter

from core.network import QNetwork, QNet_Hyperparams
from core.data_logger import DataLogger
import core.env as env


@dataclass
class DQN_Hyperparams:
    """
    Store all hyperparameters of a DQN algorithm execution
    """
    total_timesteps: int                    # Total number of steps to take in the simulation
    batch_size: int                         # Size of batch for one update
    replay_buffer_size: int                 # Size of the replay buffer
    num_envs: int                           # Number of parallel environments
    update_frequency: int                   # Number of steps explored before an update is done
    num_warmup_samples: int                 # Number of steps explored before training starts
    target_network_update_frequency: int    # Number of steps explored before the target network gets updated
    tau: float                              # Decay factor for updating the target network
    epsilon_start: float                    # Start value of epsilon of the epsilon-greedy exploration
    epsilon_end: float                      # Minimum value of epsilon of the epsilon-greedy exploration
    epsilon_decay: float                    # Decay rate of epsilon of the epsilon-greedy exploration
    gamma: float                            # Discount factor of the return
    max_gradient_norm: float                # Maximum value of a gradient
    write_per_env_statistics: bool          # If true, every environment writes its statistics to tensorboard
    num_test_episodes: int                  # Number of full episodes collected during testing
    test_frequency: int                     # Every test_frequency updates a test is run


@dataclass
class ReplayBufferSamples:
    """
    One return value of the replay buffer (State, Action, Reward, State, Terminal States)
    """
    observations: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    next_observations: torch.Tensor
    dones: torch.Tensor


class Replay_Buffer:
    """
    Create a FIFO replay buffer, which can be sampled at random. 

    Inputs:
    - int buffer_size: Maximum number of elements in the buffer before the first one is overwritten.
    - int obs_space_size: Size of one observation space.
    - torch.device device: Device on which the buffer should be storing the elements (CPU or CUDA). 

    Outputs:
    - Replay_Buffer: Class for the Replay Buffer.
    """

    def __init__(self, buffer_size: int, obs_space_size: int, device: torch.device):
        self.buffer_size = buffer_size
        self.obs_space_size = obs_space_size
        self.device = device

        self.observations = torch.zeros((self.buffer_size, self.obs_space_size), dtype=torch.float32, device=self.device)
        self.next_observations = torch.zeros((self.buffer_size, self.obs_space_size), dtype=torch.float32, device=self.device)

        self.actions = torch.zeros((self.buffer_size), dtype=torch.int64, device=self.device)

        self.rewards = torch.zeros((self.buffer_size,), dtype=torch.float32, device=self.device)
        self.dones = torch.zeros((self.buffer_size,), dtype=torch.float32, device=self.device)

        # Prepare running variables
        self.pos = 0
        self.current_size = 0

    def add(self, obs: torch.Tensor, next_obs: torch.Tensor, action: torch.Tensor, reward: torch.Tensor, done: torch.Tensor, mask: torch.Tensor = None):
        """
        Add inputs to the replay buffer.

        Inputs:
        - torch.Tensor obs: Tensor of observations to append to the buffer.
        - torch.Tensor next_obs: Tensor of next observations to append to the buffer.
        - torch.Tensor action: Tensor of actions to append to the buffer.
        - torch.Tensor reward: Tensor of rewards to append to the buffer.
        - torch.Tensor done: Tensor of terminal states to append to the buffer.
        - torch.Tensor mask: Tensor of bools to mark which elements handed to the buffer should be stored (Optional, default is None)
        """
        # Apply the mask to the inputs + Cast to expected dtypes to avoid errors
        if mask is not None:
            obs = obs[mask].to(self.observations.dtype)
            next_obs = next_obs[mask].to(self.next_observations.dtype)
            action = action[mask].to(self.actions.dtype)
            reward = reward[mask].to(self.rewards.dtype)
            done = done[mask].to(self.dones.dtype)

        # If the mask filters everything, return the function
        if obs.shape[0] == 0:
            return

        # Create indices in the buffer which are written / overwritten (Modulo jumps to the beginning of the buffer)
        indices = (self.pos + torch.arange(obs.shape[0], device=self.device)) % self.buffer_size

        # Store data in buffer
        self.observations[indices] = obs
        self.next_observations[indices] = next_obs
        self.actions[indices] = action
        self.rewards[indices] = reward
        self.dones[indices] = done

        # Advance the position offset and update current size
        self.pos = (self.pos + obs.shape[0]) % self.buffer_size
        self.current_size = min(self.current_size + obs.shape[0], self.buffer_size)

    def sample(self, batch_size: int) -> ReplayBufferSamples:
        """
        Return a batch of size batch_size randomly sampled from the replay buffer.

        Inputs:
        - int batch_size: Batch size of the return.

        Outputs:
        - ReplayBufferSamples: Randomly sampled batch of state, action, reward, next state and terminal states pairs.
        """
        # Get area of the replay buffer that can be sampled and randomly pick elements for the batch
        batch_inds = torch.randint(0, self.current_size, (batch_size,), device=self.device)

        # Collect the selected elements from the replay buffer
        batch_observations = self.observations[batch_inds]
        batch_actions = self.actions[batch_inds]
        batch_rewards = self.rewards[batch_inds]
        batch_next_observation = self.next_observations[batch_inds]
        batch_dones = self.dones[batch_inds]

        return ReplayBufferSamples(batch_observations, batch_actions, batch_rewards, batch_next_observation, batch_dones)


class DQN:
    """
    DQN algorithm with tensorboard or datalogger writer. Training can be started via the DQN.train()-function.
    Algorithm consists of Experience Replay with a Replay Buffer, a Target Network, epsilon-greedy sampling, and gradient norm.

    Inputs:
    - QNetwork network: Model class of the Q-Network.
    - VectorEnv environment: Gymnasium environment.
    - DQN_Hyperparams dqn_hyperparams: Dataclass with all DQN hyperparameters.
    - int seed: Seed for the environments. Set to None if no seed should be used.
    - torch.device device: Device to use for training (CPU or CUDA).

    Outputs:
    - DQN: Class of DQN algorithm.

    Based on:
    - CleanRL Implementation: https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/dqn.py
    """

    def __init__(self, network: QNetwork, environment: VectorEnv, dqn_hyperparams: DQN_Hyperparams, seed: int, device: torch.device):
        # Network, Environment
        self.network = network
        self.environment = environment

        # DQN Hyperparameters
        self.total_timesteps = dqn_hyperparams.total_timesteps
        self.batch_size = dqn_hyperparams.batch_size
        self.replay_buffer_size = dqn_hyperparams.replay_buffer_size
        self.num_envs = dqn_hyperparams.num_envs
        self.update_frequency = dqn_hyperparams.update_frequency
        self.num_warmup_samples = dqn_hyperparams.num_warmup_samples
        self.target_network_update_frequency = dqn_hyperparams.target_network_update_frequency
        self.tau = dqn_hyperparams.tau
        self.epsilon_start = dqn_hyperparams.epsilon_start
        self.epsilon_end = dqn_hyperparams.epsilon_end
        self.epsilon_decay = dqn_hyperparams.epsilon_decay
        self.gamma = dqn_hyperparams.gamma
        self.max_gradient_norm = dqn_hyperparams.max_gradient_norm
        self.write_per_env_statistics = dqn_hyperparams.write_per_env_statistics
        self.num_test_episodes = dqn_hyperparams.num_test_episodes
        self.test_frequency = dqn_hyperparams.test_frequency

        # Check if parameters are working together
        if self.update_frequency % self.num_envs != 0 or self.target_network_update_frequency % self.num_envs != 0:
            raise Exception("DQN parameters UPDATE_FREQUENCY and TARGET_NETWORK_UPDATE_FREQUENCY must be multiples of NUM_ENVS.")
        if self.total_timesteps < self.num_warmup_samples:
            raise Exception("DQN parameters TOTAL_TIMESTEPS must be larger than NUM_WARMUP_SAMPLES, otherwise no updates will be done.")
        if self.num_warmup_samples < self.batch_size:
            raise Exception("DQN parameters NUM_WARMUP_SAMPLES must be larger than BATCH_SIZE, otherwise not enough elements have accumulated in the Replay Buffer.")
        if self.epsilon_decay <= 0:
            raise Exception("DQN parameter EPS_DECAY must be > 0.")
        if self.replay_buffer_size < self.batch_size:
            raise Exception("DQN parameter REPLAY_BUFFER_SIZE must be larger than BATCH_SIZE.")

        # Other parameters
        self.current_seed = seed
        self.device = device

        # Prepare target network
        target_network_hyperparams = QNet_Hyperparams(self.network.num_obs, self.network.num_actions, self.network.hidden_size, self.network.num_layers, self.network.activation, self.network.use_layernorm)
        self.target_network = QNetwork(target_network_hyperparams).to(device)
        self.target_network.load_state_dict(self.network.state_dict())

        # Prepare the replay buffer
        self.replay_buffer = Replay_Buffer(self.replay_buffer_size, self.network.num_obs, self.device)

    def decay_epsilon(self):
        """
        Update the epsilon based on a linear schedule, starting at self.epsilon_start and ending at self.epsilon_end. 
        The self.epsilon_decay influences after how many percent of explored states the epsilon should reach the lowest value.
        """
        self.epsilon = max(self.epsilon_end, self.epsilon_start - ((self.epsilon_start - self.epsilon_end) / (self.epsilon_decay * self.total_timesteps)) * self.global_step)

    def environment_step(self, writer: SummaryWriter | DataLogger = None):
        """
        Explore the environment (In Parallel) and fill the replay buffer. Use epsilon-greedy policy (Off-Policy).

        Inputs:
        - torch.utils.tensorboard.SummaryWriter | Datalogger writer: Tensorboard writer or Custom Datalogger 
            for logging the training (If None, no outputs are written).
        """
        # Advance number of explored states (Since env.reset has already looked at the first states)
        self.global_step += self.num_envs
        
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
            current_q_values = self.network(self.obs)
        # Get actions under greedy policy
        greedy_actions = torch.argmax(current_q_values, dim=1)

        # Epsilon-greedy policy
        explore_state = torch.rand((self.num_envs,), device=self.device) < self.epsilon
        action = torch.where(explore_state, random_actions, greedy_actions)

        # Execute the selected actions (Also get environment statistics via infos variable)
        next_obs, reward, terminations, truncations, infos = self.environment.step(action.to("cpu").numpy())

        # Safe state, action, reward, state and termination + info to replay buffer
        # Clone / Cast everything to to avoid modification by reference + Replay buffer expects tensors
        self.replay_buffer.add(self.obs.clone(), torch.as_tensor(next_obs, device=self.device), torch.as_tensor(action, device=self.device), torch.as_tensor(reward, device=self.device), torch.as_tensor(terminations, device=self.device), torch.as_tensor(np.invert(self.previous_done), device=self.device))

        # Save current state to running variable
        self.obs = torch.as_tensor(next_obs, device=self.device)
        # Mark if the environment has just terminated or truncated on the current step
        self.previous_done = np.logical_or(terminations, truncations)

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

    def update_step(self, optimizer: optim.Optimizer, scheduler: optim.lr_scheduler.LRScheduler, writer: SummaryWriter | DataLogger = None):
        """
        Update the Q-Network with one batch of elements.

        Inputs:
        - torch.optim.Optimizer optimizer: Optimizer class for training the Q-Network.
        - torch.optim.lr_scheduler.LRScheduler scheduler: Learning rate scheduler for optimizer
        - torch.utils.tensorboard.SummaryWriter | DataLogger writer: Tensorboard writer or Custom Datalogger for 
            logging the training (If None, no outputs are written).
        """
        # Sample batch of data from the replay buffer
        batch = self.replay_buffer.sample(self.batch_size)

        # Get greedy Q-Values of the target network for the next states for update
        with torch.no_grad():
            max_q_values, _ = self.target_network(batch.next_observations).max(dim=1)

        # Create a binary marker for terminal states -> If next state is terminal the next Q-Value is not used -> Multiply Q-Value by zero
        marker_non_terminal_states = 1.0 - batch.dones
        # Calculate the TD target value
        targets = batch.rewards + self.gamma * max_q_values * marker_non_terminal_states

        # Forward pass through Q-Network
        predicted_q_values: torch.Tensor = self.network(batch.observations)

        # Only select the Q-values to the actions we have explored in this state
        predicted_q_values_to_actions = predicted_q_values.gather(1, batch.actions.unsqueeze(-1).long()).squeeze(-1)

        # Calculate the Loss (Mean Squared Error)
        loss = F.mse_loss(targets, predicted_q_values_to_actions)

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
            if isinstance(writer, SummaryWriter):
                writer.add_scalar("Train/Loss", loss.item(), self.global_step)
                writer.add_scalar("Train/Mean Q Values", predicted_q_values_to_actions.mean().item(), self.global_step)
                writer.add_scalar("Train/Steps per Second", self.global_step / (self.full_runtime + (time.time() - self.start_time)), self.global_step)
            elif isinstance(writer, DataLogger):
                writer.track_mean_loss(loss.item(), self.global_step)
                writer.track_mean_q_values(predicted_q_values_to_actions.mean().item(), self.global_step)
                writer.track_states_per_second(self.global_step / (self.full_runtime + (time.time() - self.start_time)), self.global_step)

    def update_target_network(self):
        """
        Update the target network parameters with exponential averaging.
        """
        # Iterate over every parameter in both the target and original Q-Network
        for target_network_param, q_network_param in zip(self.target_network.parameters(), self.network.parameters()):
            # Update the target network parameter with exponential averaging
            target_network_param.data.copy_(self.tau * q_network_param.data + (1.0 - self.tau) * target_network_param.data)

    def test_model(self,  writer: SummaryWriter | DataLogger = None):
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
                writer.track_test_mean_episode_length(lengths.mean().item(), self.global_step)
                writer.track_test_mean_episode_return(returns.mean().item(), self.global_step)
        else:
            print(f"Test: Mean Episodic Return {returns.mean()},\n Std Episodic Return {returns.std()},\n Mean Episodic Length {lengths.mean()},\n Num Test Episodes {len(returns)}")

        # Close test environment
        test_environment.close()

        # Set network back in train mode to prepare for next exploration iteration
        self.network.train()

    def train(self, optimizer: optim.Optimizer, scheduler: optim.lr_scheduler.LRScheduler, test_model: bool = True, writer: SummaryWriter | DataLogger = None):
        """
        Train the Q-Network with DQN until self.total_timesteps states have been explored in the environment(s).

        Inputs:
        - torch.optim.Optimizer optimizer: Optimizer class for training the Q-Network.
        - torch.optim.lr_scheduler.LRScheduler scheduler: Learning rate scheduler for optimizer
        - bool test_model: If true, after every episode the model is tested.
        - torch.utils.tensorboard.SummaryWriter | Datalogger writer: Tensorboard writer or Custom Datalogger 
            for logging the training (If None, no outputs are written).
        """
        # Reset the environment
        next_obs, _ = self.environment.reset(seed=self.current_seed)

        # Running Variables
        self.global_step = 0  # Number of steps taken in the simulation
        self.update = 1  # Current Update Counter
        self.epsilon = self.epsilon_start
        # Temporary storage for observations and terminal states
        self.obs = torch.as_tensor(next_obs, device=self.device)
        self.previous_done = np.zeros(self.num_envs, dtype=bool)

        # Counter variables for measuring steps per second, if writer is used
        if writer is not None:
            self.full_runtime = 0
            self.start_time = time.time()

        while self.global_step < self.total_timesteps:
            # Explore environment(s)
            self.environment_step(writer)

            # If enough steps have been explored update the Q-Network
            if self.global_step > self.num_warmup_samples:
                if self.global_step % self.update_frequency == 0:
                    print(f"Update: {self.update}")

                    # One update step of the Q-Network
                    self.update_step(optimizer, scheduler, writer)

                    # If requested and enough updates have been done, test the model
                    if test_model and self.update % self.test_frequency == 0:
                        # If requested, store the time the model expolered and trained
                        if writer is not None:
                            self.full_runtime += (time.time() - self.start_time)
                        
                        # Test the model
                        self.test_model(writer)
                        
                        # Counter variables for measuring steps per second, if writer is used
                        if writer is not None:
                            self.start_time = time.time()

                    self.update += 1

                # If the enough states have been explored, update the target network parameters
                if self.global_step % self.target_network_update_frequency == 0:
                    self.update_target_network()
