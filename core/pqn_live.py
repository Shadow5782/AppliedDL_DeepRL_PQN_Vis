import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import time

from dataclasses import dataclass

# Handle component imports relative to the execution context
if not __name__ == "__main__":
    from core.network import QNetwork, QNet_Hyperparams
    from core.memory_tracker import PeakMemoryTracker
    import core.env as env
else:
    from network import QNetwork, QNet_Hyperparams
    from memory_tracker import PeakMemoryTracker
    import env


@dataclass
class Data_Exchange:
    """
    Datablock sent to the visualization of a live result. The strings in the results dictionary match the 
    strings in the dictionary created by the custom datalogger.
    """
    current_step: int               # Current step of the result(s)
    results: dict                   # Dictionary with one or more results for the visualization


class Live_PQN:
    """
    PQN algorithm as generator, yields live results. Training can be started via the Live_PQN.train()-function.
    Algorithm consists of Online-Sampling, lambda-returns, epsilon-greedy sampling, and gradient norm.

    Outputs:
    - Live_PQN: Class of Live_PQN algorithm.

    Based on:
    - CleanRL Implementation: https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/pqn.py
    - Implementation from the Paper: https://github.com/mttga/purejaxql/blob/main/purejaxql/pqn_craftax
    """
    
    def __init__(self):
        # Global Hyperparameters 
        self.use_cuda = True # Only if available
        self.seed = 1335  # Fixed seed for reproducability

        # PQN Hyperparameters (Hardcoded, Based on PQN_config_vis.yaml)
        self.total_timesteps = 100000
        self.num_minibatches = 5

        self.num_envs = 64
        self.epsilon_start = 1.0
        self.epsilon_end = 0.2
        self.epsilon_decay = 1.0
        self.gamma = 0.99
        self.learning_rate = 0.0003
        self.max_gradient_norm = 10

        self.test_frequency = 2
        self.num_test_episodes = 100
        
        self.hidden_size = 256
        self.num_layers = 2
        self.activations = "relu"

        # Other parameters
        self.device = torch.device("cuda") if torch.cuda.is_available() and self.use_cuda else torch.device("cpu")

        # Fix the seed (Nicer reproducability of the live experiments)
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        
        # Environment
        self.environment, self.num_obs, self.num_actions = env.create_cartpole_env(self.num_envs)

        # PQN Hyperparameters (Changeable by visualization)
        self.timesteps = 0
        self.lambda_return = 0
        self.num_epochs = 0
        self.use_layernorm = True

    def decay_epsilon(self):
        """
        Update the epsilon based on a linear schedule, starting at self.epsilon_start and ending at self.epsilon_end. 
        The self.epsilon_decay influences after how many percent of explored states the epsilon should reach the lowest value.
        """
        self.epsilon = max(self.epsilon_end, self.epsilon_start - ((self.epsilon_start - self.epsilon_end) / (self.epsilon_decay * self.total_timesteps)) * self.global_step)

    def rollout_observations(self):
        """
        Explore the environment (In Parallel). Use epsilon-greedy policy (Off-Policy). Results will be yielded in a Data_Exchange class.

        In Paper: Algorithm 1 Line 4 - 8.
        """
        for env_step in range(self.timesteps):  # In Paper: Loop in Algorithm 1 Line 4 
            # Advance number of explored states (Since env.reset has already looked at the first states)
            self.global_step += self.num_envs

            # Store the explored states and terminal states
            self.obs[env_step] = self.next_obs
            self.dones[env_step] = self.next_done

            # Update epsilon for the epsilon greedy exploration
            self.decay_epsilon()

            # Get random actions
            random_actions = torch.randint(0, self.network.num_actions, (self.num_envs,)).to(self.device)

            # Get Q-Values of the network (No gradients here, only exploration)
            with torch.no_grad():
                current_q_values = self.network(self.next_obs)
            # Get actions under greedy policy
            current_greedy_q_values, greedy_actions = current_q_values.max(dim=1)
            # Store the greedy q-values for lambda returns later
            self.q_values[env_step] = current_greedy_q_values

            # Epsilon-greedy policy
            explore_state = torch.rand((self.num_envs,)).to(self.device) < self.epsilon
            action = torch.where(explore_state, random_actions, greedy_actions)
            # Store explored actions
            self.actions[env_step] = action

            # Execute the selected actions (Also get environment statistics via infos variable)
            next_obs, reward, terminations, truncations, _ = self.environment.step(action.to("cpu").numpy())

            # Store rewards for the action
            self.rewards[env_step] = torch.as_tensor(reward, dtype=torch.float32, device=self.device)

            # Check for terminal and truncated states
            next_done = np.logical_or(terminations, truncations)

            # Store terminated states
            self.terminations[env_step] = torch.as_tensor(terminations, dtype=torch.float32, device=self.device)

            # Temporary storage for observations and terminated and truncated states
            self.next_obs = torch.as_tensor(next_obs, dtype=torch.float32, device=self.device)
            self.next_done = torch.as_tensor(next_done, dtype=torch.float32, device=self.device)

            # Yield epsilons
            yield Data_Exchange(self.global_step, {
                "epsilons": self.epsilon
            })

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

    def train_one_episode(self, optimizer: optim.Optimizer, scheduler: optim.lr_scheduler.LRScheduler):
        """
        Sample from the explored paths and perform Q-Network updates. This is one contained loop that performs 
        updates based on the fixed results of the exploration. After this function the exploration will be renewed.
        Results will be yielded in a Data_Exchange class.

        In Paper: Algorithm 1 Line 11 - 16.

        Inputs:
        - torch.optim.Optimizer optimizer: Optimizer class for training the Q-Network.
        - torch.optim.lr_scheduler.LRScheduler scheduler: Learning rate scheduler for optimizer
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

                # Track the number of updates
                self.num_updates += 1

        # Yield last loss, last mean Q-values, and steps per second
        self.full_runtime += (time.time() - self.start_time)
        yield Data_Exchange(self.global_step, {
            "states_per_second": self.global_step / self.full_runtime,
            "mean_q_values": predicted_q_values_to_actions.mean().item(),
            "mean_loss": loss.item()
        })
            

    def test_model(self):
        """
        Test how a greedy agent would perform with the current Q-Network. Does self.num_test_episodes episodes and
        logs the returns and episode lengths. Results are yielded as a Data_Exchange class.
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
        test_obs, _ = test_environment.reset(seed=self.seed)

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

        # Write test results
        yield Data_Exchange(self.global_step, {
            "test_mean_episode_length": lengths.mean().item(),
            "test_mean_episode_return": returns.mean().item()
        })

        # Close test environment
        test_environment.close()

        # Set network back in train mode to prepare for next exploration iteration
        self.network.train()
    
    def train(self, timesteps: int, lambda_return: float, num_epochs: int, use_layernorm: bool):
        """
        Train the Q-Network with PQN until self.total_timesteps states have been explored in the environment(s).
        This is a generator function that yields Data_Exchange classes with intermediate results from the training.

        In Paper: Algorithm 1 Line 1 - 3, 9, and 17 - 18.
        (The other parts of the algorithm are handled by the functions above).

        Inputs:
        - int timesteps: Configurable hyperparameter for number of steps to explore per environment.
        - float lambda_return: Configurable hyperparameter for calculating the lambda returns.
        - int num_epochs: Configurable hyperparameter for how many update loops should be done per exploration.
        - bool use_layernorm: Configurable hyperparameter if the model should have layernorm.
        """
        # Set hyperparameters from input
        self.timesteps = timesteps
        self.lambda_return = lambda_return
        self.num_epochs = num_epochs
        self.use_layernorm = use_layernorm

        # Storage Variables
        self.obs = torch.zeros((self.timesteps, self.num_envs, self.num_obs), device=self.device)   # Store the observations
        self.actions = torch.zeros((self.timesteps, self.num_envs), device=self.device)                     # Store the actions
        self.rewards = torch.zeros((self.timesteps, self.num_envs), device=self.device)                     # Store the rewards
        self.q_values = torch.zeros((self.timesteps, self.num_envs), device=self.device)                    # Store the q-values (Used in lambda-returns)
        self.terminations = torch.zeros((self.timesteps, self.num_envs), device=self.device)                # 1 if the env terminated in this step (truncations excluded)
        self.dones = torch.zeros((self.timesteps, self.num_envs), device=self.device)                       # Store if the environment has reached a terminal state

        # Network
        self.network = QNetwork(QNet_Hyperparams(self.num_obs, self.num_actions, self.hidden_size, self.num_layers, self.activations, self.use_layernorm)).to(self.device)

        # Prepare optimizer and learning rate scheduler
        optimizer = optim.RAdam(self.network.parameters(), self.learning_rate)
        optimizer.zero_grad()

        # Calcualte the number of updates for PQN
        states_per_cycle = self.num_envs * self.timesteps
        num_iterations = self.total_timesteps // states_per_cycle
        if self.total_timesteps % states_per_cycle != 0:
            num_iterations += 1     # If the number of states explored per cycle does not fit into the total number of timesteps one additional cycle is run
        num_updates = num_iterations * self.num_epochs * self.num_minibatches
        # Initialize LR scheduler based on the calcualted number of updates
        scheduler = optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=1e-20 / self.learning_rate, total_iters=num_updates)

        # Calculate minibatch size
        self.minibatch_size = (self.num_envs * self.timesteps) // self.num_minibatches

        # Prepare update counter
        self.num_updates = 0

        # Start time of algorithm
        start_time = time.time()

        # Start memory tracking
        with PeakMemoryTracker(self.device) as tracker:
            # Reset the environment
            next_obs, _ = self.environment.reset(seed=self.seed)

            # Running Variables
            self.global_step = 0  # Number of steps taken in the simulation
            self.episode = 1  # Current Episode Counter
            self.epsilon = self.epsilon_start
            # Temporary storage for observations and terminal states
            self.next_obs = torch.as_tensor(next_obs, device=self.device)
            self.next_done = torch.zeros(self.num_envs, device=self.device)

            # Counter variables for measuring steps per second
            self.full_runtime = 0

            while self.global_step < self.total_timesteps:  # In Paper: Loop in Algorithm 1 Line 3
                # Counter variables for measuring steps per second
                self.start_time = time.time()

                # Explore environment(s)
                yield from self.rollout_observations()

                # Calculte lambda returns
                self.calculate_target_values()

                # Train the Q-Network
                yield from self.train_one_episode(optimizer, scheduler)

                # Test the model
                # Only run the test every self.test_frequency episode
                if self.episode % self.test_frequency == 0:
                    yield from self.test_model()

                self.episode += 1

        # Time the runtime of the algorithm
        runtime = time.time() - start_time

        # Write final logging data
        yield Data_Exchange(self.global_step, {
            "max_memory_consumption": tracker.peak_cpu_mb + tracker.peak_gpu_mb,
            "total_runtime": runtime,
            "number_of_updates": self.num_updates
        })


if __name__ == "__main__":
    # Used for testing
    live_pqn = Live_PQN()

    for index, result in enumerate(live_pqn.train(10, 0.9, 4)):
        print(f"{index}: {result}")
