import torch
import torch.nn as nn

class QNetwork(nn.Module):
    def __init__(self, num_obs: int, num_actions: int, hidden_size: int, num_layers: int, activation: str = "relu", use_layernorm: bool = True):
        """
        Create Q-Network based on configuration. num_obs defines the number of inputs, while num_actions defines the number of outputs.
        The model consists of num_layers hidden layers with the size hidden_size. An output layer with num_actions neurons is also defined.
        Thus the model has num_layers + 1 layers. The structure is as follows: Linear -> LayerNorm (if use_layernorm is true) -> Activation.
        Currently "relu", "tanh", "gelu" are supported.

        Inputs:
        - int num_obs: Size of input layer.
        - int num_actions: Size of output layer.
        - int hidden_size: Size of a hidden layer.
        - int num_layers: Number of hidden layers.
        - str activation: Activations to use in all hidden layers ("relu", "tanh", "gelu")
        - bool use_layernorm: If true, LayerNorm is used in all hidden layers.

        Outputs:
        - QNetwork: Class of Q-Network.

        """

        super(QNetwork, self).__init__()

        self.model = nn.Sequential()

        # Create hidden layers
        for i in range(num_layers):
            self.model.append(nn.Linear(hidden_size if i != 0 else num_obs, hidden_size, bias=not use_layernorm))  # If layernorm is used, bias is replaced by affine transformation
            if use_layernorm:
                self.model.append(nn.LayerNorm(hidden_size))
            if activation == "relu":
                self.model.append(nn.ReLU())
            elif activation == "tanh":
                self.model.append(nn.Tanh())
            elif activation == "gelu":
                self.model.append(nn.GELU())
            else:
                raise NotImplementedError(f"Activation type {activation} is not implemented")

        # Create output layer
        self.out = nn.Linear(hidden_size, num_actions)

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
        