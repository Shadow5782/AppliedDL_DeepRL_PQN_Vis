import gymnasium as gym
from gymnasium.vector import VectorEnv

def create_cartpole_env(num_envs: int = 1, env_mode: str = "vector_entry_point", normalized: bool = False) -> tuple[VectorEnv, int, int]:
    """
    Create the CartPole environment. If the environment should render to a window the output, num_envs must be 1.
    https://gymnasium.farama.org/environments/classic_control/cart_pole/

    Inputs:
    - int num_envs: Number of vectorized environments.
    - str env_mode: Mode of the environment ("human", "vector_entry_point", "rgb_array").
    - bool normalized: If true, the observations of the enviornment are normalized with a running mean and variance.
    
    Outputs:
    - VectorEnv: Vectorized Environment of CartPole
    - int: Number of observations of CartPole
    - int: Number of actions (Q-Values) for CartPole
    """
    
    if env_mode == "human" and num_envs == 1:
        env = gym.make_vec("CartPole-v1", render_mode="human")
    elif env_mode == "vector_entry_point" and num_envs >= 1:
        # Use the fast vectorized implementation (not "sync")
        env = gym.make_vec("CartPole-v1", num_envs=num_envs, vectorization_mode="vector_entry_point")
    elif env_mode == "rgb_array" and num_envs >= 1:
        # Environment with RGB-Array render for web visualization
        env = gym.make_vec("CartPole-v1", num_envs=4, vectorization_mode="vector_entry_point", render_mode="rgb_array")
    else:
        raise Exception(f"Cartpole environment can't be run with the following configuration: num_envs = {num_envs}, env_mode = {env_mode}")

    # If requested, normalize the observations
    if normalized:
        env = gym.wrappers.vector.NormalizeObservation(env)

    # Add statistics tracker to environment
    env = gym.wrappers.vector.RecordEpisodeStatistics(env)

    # Hard coded for cartpole environment
    num_obs = 4
    num_actions = 2  # One Q-Value for every action (Even though action is encoded in one value in the env)

    return env, num_obs, num_actions