import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np

from dataclasses import dataclass

# Handle component imports relative to the execution context
if not __name__ == "__main__":
    from core.network import QNetwork, QNet_Hyperparams
    import core.env as env
else:
    from network import QNetwork, QNet_Hyperparams
    import env


@dataclass
class Exploration_Datablock:
    """
    Datablock sent to the visualization of a live exploration step.
    """
    current_states: torch.Tensor                    # Tensor with the observations at the current states, Shape: (num_envs, 4)
    current_states_render: tuple[np.ndarray]        # Tuple with the RGB renders of the current states
    q_values: torch.Tensor                          # Q-Values of the current network based on the states, Shape: (num_envs, 2)
    q_value_actions: torch.Tensor                   # Selected actions based on the Q-Values, Shape: (num_envs)
    random_actions: torch.Tensor                    # Random actions for the epsilon-greedy exploration, Shape: (num_envs)
    current_epsilon: float                          # Float of the current epsilon
    choosen_epsilon_greedy_action: torch.Tensor     # Selected actions for exploration, Shape: (num_envs)
    source_of_choosen_action: torch.Tensor          # Index of the action source, 1 -> Random, 0 -> Q-Network,  Shape: (num_envs)
    rewards: torch.Tensor                           # Rewards gotten from the actions, Shape: (num_envs)
    next_states: torch.Tensor                       # Tensor with the observations at the next states, Shape: (num_envs, 4)
    next_states_render: tuple[np.ndarray]           # Tuple with the RGB renders of the next states


@dataclass
class LambdaReturn_Datablock:
    """
    Datablock sent to the visualization of a live lambda return calculation step.
    """
    q_values: torch.Tensor                          # Q-Values of the current network based on the states, Shape: (num_envs, 2)
    max_q_values: torch.Tensor                      # Maximum Q-Values of the current network, Shape: (num_envs)
    current_lambda: float                           # Lambda hyperparameter (Will not change over training)
    returns: torch.Tensor                           # Calculated lambda return values, Shape: (num_envs)


@dataclass
class TrainingEpoch_Datablock:
    """
    Datablock sent to the visualization of before one training epoch is run.
    """
    observation_list: torch.Tensor                  # Flattended list of all states, Shape: (num_states, 4)
    rendered_observations_list: np.ndarray          # Flattended list of all states rendered as rgb arrays: (num_states, 600, 400, 3)
    actions_list: torch.Tensor                      # Flattended list of all actions, Shape: (num_states)
    returns_list: torch.Tensor                      # Flattended list of all returns, Shape: (num_states)
    batch_indices: np.ndarray                       # List of indices in which order the states are put into the minibatches, Shape: (num_states - n)
                                                    # Important: This list can be n elements shorter, since terminal states are excluded from training
    current_epoch: int                              # Index of current epoch (starts at 0)


@dataclass
class TrainingIteration_Datablock:
    """
    Datablock sent to the visualization of a live training step.
    """
    batch_states: torch.Tensor                      # List of states for the current batch (Can be n elements shorter, See above), Shape (BatchSize - n, 4)
    batch_actions: torch.Tensor                     # List of actions for the current batch, Shape (BatchSize - n, 4)
    batch_returns: torch.Tensor                     # List of returns for the current batch, Shape (BatchSize - n, 4)
    batch_q_values: torch.Tensor                    # List of q-values for the current batch, Shape (BatchSize - n, 2)
    batch_selected_q_values: torch.Tensor           # List of q-values corresponding to the actions for the current batch, Shape (BatchSize - n)
    loss: float                                     # MSE loss for the current batch


class Vis_PQN:
    """
    PQN algorithm as generator, yields live values about every step in training. Training can be started via the Vis_PQN.train()-function.
    Algorithm consists of Online-Sampling, lambda-returns, epsilon-greedy sampling, and gradient norm.

    Outputs:
    - Vis_PQN: Class of Vis_PQN algorithm.

    Based on:
    - CleanRL Implementation: https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/pqn.py
    - Implementation from the Paper: https://github.com/mttga/purejaxql/blob/main/purejaxql/pqn_craftax
    """
    
    def __init__(self, num_envs: int, timesteps: int, num_epochs: int, num_minibatches: int):
        # Global Hyperparameters 
        self.use_cuda = True
        self.seed = 1337

        # PQN Hyperparameters (Hardcoded)
        self.total_timesteps = 100000
        self.num_epochs = num_epochs
        self.num_minibatches = num_minibatches

        self.num_envs = num_envs
        self.timesteps = timesteps
        self.epsilon_start = 1.0
        self.epsilon_end = 0.05
        self.epsilon_decay = 0.2
        self.lambda_return = 0.95
        self.gamma = 0.99
        self.learning_rate = 0.0003
        self.max_gradient_norm = 10
        
        self.hidden_size = 256
        self.num_layers = 2
        self.activations = "relu"
        self.use_layernorm = True

        # Other parameters
        self.device = torch.device("cuda") if torch.cuda.is_available() and self.use_cuda else torch.device("cpu")
        
        # Network, Environment
        self.environment, self.num_obs, self.num_actions = env.create_cartpole_env(self.num_envs, env_mode="rgb_array")
        self.network = QNetwork(QNet_Hyperparams(self.num_obs, self.num_actions, self.hidden_size, self.num_layers, self.activations, self.use_layernorm)).to(self.device)

        # Calculate minibatch size
        self.minibatch_size = (self.num_envs * self.timesteps) // self.num_minibatches
        
        # Storage Variables
        self.obs = torch.zeros((self.timesteps, self.num_envs, self.network.num_obs), device=self.device)   # Store the observations
        self.actions = torch.zeros((self.timesteps, self.num_envs), device=self.device)                     # Store the actions
        self.rewards = torch.zeros((self.timesteps, self.num_envs), device=self.device)                     # Store the rewards
        self.q_values = torch.zeros((self.timesteps, self.num_envs), device=self.device)                    # Store the q-values (Used in lambda-returns)
        self.q_values_full = torch.zeros((self.timesteps, self.num_envs, self.num_actions), device=self.device)            # Store the full q-value output (Used only in the visualization)
        self.terminations = torch.zeros((self.timesteps, self.num_envs), device=self.device)                # 1 if the env terminated in this step (truncations excluded)
        self.dones = torch.zeros((self.timesteps, self.num_envs), device=self.device)                       # Store if the environment has reached a terminal state

        self.rendered_obs = np.zeros((self.timesteps, self.num_envs, 400, 600, 3), dtype=np.uint8)          # Store the rendered environment rgb arrays for visualization

    def decay_epsilon(self):
        """
        Update the epsilon based on a linear schedule, starting at self.epsilon_start and ending at self.epsilon_end. 
        The self.epsilon_decay influences after how many percent of explored states the epsilon should reach the lowest value.
        """
        self.epsilon = max(self.epsilon_end, self.epsilon_start - ((self.epsilon_start - self.epsilon_end) / (self.epsilon_decay * self.total_timesteps)) * self.global_step)

    def rollout_observations(self):
        """
        Explore the environment (In Parallel). Use epsilon-greedy policy (Off-Policy). 
        Yield live results of the exploration with an Exploration_Datablock class every iteration.

        In Paper: Algorithm 1 Line 4 - 8.
        """
        for env_step in range(self.timesteps):  # In Paper: Loop in Algorithm 1 Line 4 
            # Advance number of explored states (Since env.reset has already looked at the first states)
            self.global_step += self.num_envs

            # Store the explored states and terminal states
            self.obs[env_step] = self.next_obs
            self.dones[env_step] = self.next_done
            self.rendered_obs[env_step] = self.next_obs_rendered

            # Update epsilon for the epsilon greedy exploration
            self.decay_epsilon()

            # Get random actions
            random_actions = torch.randint(0, self.network.num_actions, (self.num_envs,), device=self.device)

            # Get Q-Values of the network (No gradients here, only exploration)
            with torch.no_grad():
                current_q_values: torch.Tensor = self.network(self.next_obs)
            # Get actions under greedy policy
            current_greedy_q_values, greedy_actions = current_q_values.max(dim=1)
            # Store the greedy q-values for lambda returns later
            self.q_values[env_step] = current_greedy_q_values
            self.q_values_full[env_step] = current_q_values

            # Epsilon-greedy policy
            explore_state = torch.rand((self.num_envs,), device=self.device) < self.epsilon
            action = torch.where(explore_state, random_actions, greedy_actions)
            # Store explored actions
            self.actions[env_step] = action

            # Execute the selected actions (Also get environment statistics via infos variable)
            next_obs, reward, terminations, truncations, _ = self.environment.step(action.to("cpu").numpy())

            self.next_obs_rendered = np.stack(self.environment.render())

            # Store rewards for the action
            self.rewards[env_step] = torch.as_tensor(reward, dtype=torch.float32, device=self.device)

            # Check for terminal and truncated states
            next_done = np.logical_or(terminations, truncations)

            # Store terminated states
            self.terminations[env_step] = torch.as_tensor(terminations, dtype=torch.float32, device=self.device)

            # Temporary storage for observations and terminated and truncated states
            self.next_obs = torch.as_tensor(next_obs, dtype=torch.float32, device=self.device)
            self.next_done = torch.as_tensor(next_done, dtype=torch.float32, device=self.device)

            # Yield live results
            yield Exploration_Datablock(
                self.obs[env_step].clone().to("cpu"),
                self.rendered_obs[env_step],
                current_q_values.clone().to("cpu"),
                greedy_actions.clone().to("cpu"),
                random_actions.clone().to("cpu"),
                self.epsilon,
                self.actions[env_step].clone().to("cpu"),
                explore_state.clone().to("cpu"),
                self.rewards[env_step].clone().to("cpu"),
                self.next_obs.clone().to("cpu"),
                self.next_obs_rendered
            )

    def calculate_target_values(self):
        """
        Calculate the lambda-returns recursively. These will serve as the target values for the Q-Network.
        Yield live results of the recursive calculation with a LambdaReturn_Datablock class every iteration.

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
                    current_q_values: torch.Tensor = self.network(self.next_obs)
                    current_max_q_values, _ = torch.max(current_q_values, dim=-1)
                
                # Calculate Lambda Return (No lambda here since R == Greedy Q-Value)
                self.returns[timestep] = self.rewards[timestep] + self.gamma * (current_max_q_values * marker_non_terminal_states)

                # Yield live results
                yield LambdaReturn_Datablock(
                    current_q_values.clone().to("cpu"),
                    current_max_q_values.clone().to("cpu"),
                    self.lambda_return,
                    self.returns[timestep].clone().to("cpu")
                )

            # Case: Next timestep has been explored -> Return was calculated in the previous run through this loop
            else:
                # Binary marker for episode continuation -> If the episode ended in this step, the next timestep belongs to a new episode
                # -> Do not use the return of the next timestep (lambda becomes zero, only the Q-Value of the final state is used)
                marker_episode_continues = 1.0 - self.dones[timestep + 1]
                effective_lambda = self.lambda_return * marker_episode_continues
                
                # Calculate Lambda Return
                self.returns[timestep] = self.rewards[timestep] + self.gamma * ((effective_lambda * self.returns[timestep + 1] + (1 - effective_lambda) * self.q_values[timestep + 1]) * marker_non_terminal_states)

                # Yield live results
                yield LambdaReturn_Datablock(
                    self.q_values_full[timestep + 1].clone().to("cpu"),
                    self.q_values[timestep + 1].clone().to("cpu"),
                    self.lambda_return,
                    self.returns[timestep].clone().to("cpu")
                )

    def train_one_episode(self, optimizer: optim.Optimizer, scheduler: optim.lr_scheduler.LRScheduler):
        """
        Sample from the explored paths and perform Q-Network updates. This is one contained loop that performs 
        updates based on the fixed results of the exploration. After this function the exploration will be renewed.
        Results will be yielded in a TrainingEpoch_Datablock class and a TrainingIteration_Datablock class.

        In Paper: Algorithm 1 Line 11 - 16.

        Inputs:
        - torch.optim.Optimizer optimizer: Optimizer class for training the Q-Network.
        - torch.optim.lr_scheduler.LRScheduler scheduler: Learning rate scheduler for optimizer
        """
        # Flatten all observations, actions, and returns to make batching easier
        batch_obs = self.obs.reshape((-1, self.network.num_obs))
        batch_rendered_obs = self.rendered_obs.reshape(-1, 400, 600, 3)
        batch_actions = self.actions.flatten()
        batch_returns =  self.returns.flatten()

        # Get a list of the indices of all (state, action, return) elements
        # Skip the ignored reset steps (Autoreset of the environment): Their action had no effect and their target is meaningless
        element_indices = np.nonzero(self.dones.flatten().cpu().numpy() == 0)[0]

        for epoch in range(self.num_epochs):  # In Paper: Loop in Algorithm 1 Line 11
            # Shuffle the list of indices to get a random selection
            np.random.shuffle(element_indices)

            # Yield live results
            yield TrainingEpoch_Datablock(
                batch_obs.clone().to("cpu"),
                batch_rendered_obs,
                batch_actions.clone().to("cpu"),
                batch_returns.clone().to("cpu"),
                element_indices,
                epoch
            )
            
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

                # Yield live results
                yield TrainingIteration_Datablock(
                    batch_obs[minibatch_indices].clone().to("cpu"),
                    batch_actions[minibatch_indices].clone().to("cpu"),
                    batch_returns[minibatch_indices].clone().to("cpu"),
                    predicted_q_values.clone().to("cpu"),
                    predicted_q_values_to_actions.clone().to("cpu"),
                    loss.item()
                )
    
    def train(self):
        """
        Train the Q-Network with PQN until self.total_timesteps states have been explored in the environment(s).
        This is a generator function that yields Exploration_Datablock, LambdaReturn_Datablock, TrainingEpoch_Datablock, 
        or Training_Datablock classes with intermediate values from the training.

        In Paper: Algorithm 1 Line 1 - 3, 9, and 17 - 18.
        (The other parts of the algorithm are handled by the functions above).
        """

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

        # Reset the environment
        next_obs, _ = self.environment.reset(seed=self.seed)
        # Get an RGB image of the current states
        next_obs_rendered = np.stack(self.environment.render())

        # Running Variables
        self.global_step = 0  # Number of steps taken in the simulation
        self.epsilon = self.epsilon_start
        # Temporary storage for observations and terminal states
        self.next_obs = torch.as_tensor(next_obs, device=self.device)
        self.next_obs_rendered = next_obs_rendered
        self.next_done = torch.zeros(self.num_envs, device=self.device)

        while self.global_step < self.total_timesteps:  # In Paper: Loop in Algorithm 1 Line 3
            # Explore environment(s)
            yield from self.rollout_observations()

            # Calculte lambda returns
            yield from self.calculate_target_values()

            # Train the Q-Network
            yield from self.train_one_episode(optimizer, scheduler)


if __name__ == "__main__":
    # Used for testing
    vis_pqn = Vis_PQN(4, 10, 4, 4)

    for index, result in enumerate(vis_pqn.train()):
        print(f"{index}: {result}")
