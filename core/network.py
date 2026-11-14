import torch
import torch.nn as nn
from dataclasses import dataclass

@dataclass
class QNet_Hyperparams:
    """
    Store all hyperparameters of a Q-Network
    """
    num_obs: int            # Size of input layer
    num_actions: int        # Size of output layer
    hidden_size: int        # Size of a hidden layer
    num_layers: int         # Number of hidden layers
    activation: str         # Activations to use in all hidden layers ("relu", "tanh", "gelu")
    use_layernorm: bool     # If true, LayerNorm is used in all hidden layers


class QNetwork(nn.Module):
    def __init__(self, network_config: QNet_Hyperparams):
        """
        Create Q-Network based on configuration. num_obs defines the number of inputs, while num_actions defines the number of outputs.
        The model consists of num_layers hidden layers with the size hidden_size. An output layer with num_actions neurons is also defined.
        Thus the model has num_layers + 1 layers. The structure is as follows: Linear -> LayerNorm (if use_layernorm is true) -> Activation.
        Currently "relu", "tanh", "gelu" are supported.

        Inputs:
        - QNet_Hyperparams network_config: Config class with all configuration parameters.

        Outputs:
        - QNetwork: Class of Q-Network.

        """

        super(QNetwork, self).__init__()

        # Translate Q-Network hyperparameters to class variables
        self.num_obs = network_config.num_obs
        self.num_actions = network_config.num_actions
        self.hidden_size = network_config.hidden_size
        self.num_layers = network_config.num_layers
        self.activation = network_config.activation
        self.use_layernorm = network_config.use_layernorm

        self.model = nn.Sequential()

        # Create hidden layers
        for i in range(self.num_layers):
            self.model.append(nn.Linear(self.hidden_size if i != 0 else self.num_obs, self.hidden_size, bias=not self.use_layernorm))  # If layernorm is used, bias is replaced by affine transformation
            if self.use_layernorm:
                self.model.append(nn.LayerNorm(self.hidden_size))
            if self.activation == "relu":
                self.model.append(nn.ReLU())
            elif self.activation == "tanh":
                self.model.append(nn.Tanh())
            elif self.activation == "gelu":
                self.model.append(nn.GELU())
            else:
                raise NotImplementedError(f"Activation type {self.activation} is not implemented")

        # Create output layer
        self.out = nn.Linear(self.hidden_size, self.num_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the Q-Network.

        Inputs:
        - Tensor x: Observations.

        Outputs:
        - Tensor: Q-Values predicted for each action.
        """

        x = self.model(x)
        x = self.out(x)
        return x
        