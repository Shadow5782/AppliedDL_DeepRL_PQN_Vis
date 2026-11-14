import gymnasium as gym
from gymnasium.core import Env
from gymnasium.vector import VectorEnv

def create_cartpole_env(num_envs: int = 1, render_env: bool = False, normalized: bool = False) -> Env | VectorEnv:
    """
    Create the CartPole environment. If the environment should render the output, num_envs must be 1.
    https://gymnasium.farama.org/environments/classic_control/cart_pole/

    Inputs:
    - int num_envs: Number of vectorized environments.
    - bool render_env: If true, the environment renders to a separate window.
    - bool normalized: If true, the observations of the enviornment are normalized with a running mean and variance.
    
    Outputs:
    - Env | VectorEnv: (Vectorized) Environment of CartPole
    """
    
    if render_env and num_envs != 1:
        raise Exception("Cartpole environment can't be run in render mode with more than one envs.")
    elif render_env and num_envs == 1:
        env = gym.make("CartPole-v1", render_mode="human")
    elif num_envs == 1:
        env = gym.make("CartPole-v1")
    elif num_envs > 1:
        # Use the fast vectorized implementation (not "sync")
        env = gym.make_vec("CartPole-v1", num_envs=num_envs, vectorization_mode="vector_entry_point")
    else:
        raise Exception(f"Cartpole environment can't be run with the following configuration: num_envs = {num_envs}, render_env = {render_env}")

    # If requested, normalize the observations
    if normalized:
        if num_envs > 1:
            env = gym.wrappers.vector.NormalizeObservation(env)
        else:
            env = gym.wrappers.NormalizeObservation(env)

    # Add statistics tracker to environment
    if num_envs > 1:
        env = gym.wrappers.vector.RecordEpisodeStatistics(env)
    else:
        env = gym.wrappers.RecordEpisodeStatistics(env)
    

    return env