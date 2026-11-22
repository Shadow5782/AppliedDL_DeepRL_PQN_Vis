import time
import pickle
import numpy as np


class DataLogger:
    """
    Class for logging data during training and testing for the web visualization. 
    Can be used instead of the tensorboard summary writer in DQN and PQN.

    Outputs:
    - DataLogger: DataLogger class.

    """
    def __init__(self):
        # Train States
        self.states_per_second = []
        self.mean_q_values = []
        self.mean_loss = []
        self.epsilons = []

        # Test States
        self.test_mean_episode_length = []
        self.test_mean_episode_return = []

        # Overall states
        self.max_memory_consumption = 0
        self.total_runtime = 0
        self.number_of_updates = 0

    def track_states_per_second(self, value: float, step: int):
        self.states_per_second.append([step, value])

    def track_mean_q_values(self, value: float, step: int):
        self.mean_q_values.append([step, value])

    def track_mean_loss(self, value: float, step: int):
        self.mean_loss.append([step, value])

    def track_epsilons(self, value: float, step: float):
        self.epsilons.append([step, value])

    def track_test_mean_episode_length(self, value: float, step: int):
        self.test_mean_episode_length.append([step, value])

    def track_test_mean_episode_return(self, value: float, step: int):
        self.test_mean_episode_return.append([step, value])

    def track_max_memory_consumption(self, value: float):
        # Tracks memory consumption in MB
        self.max_memory_consumption = value

    def track_total_runtime(self, start_time: float):
        self.total_runtime = time.time() - start_time

    def track_number_of_updates(self):
        self.number_of_updates += 1

    def store_results(self, path: str):
        """
        Store the save results to disk as a pickle file.

        Inputs:
        - str path: Path of the pickle file.
        """
        # Translate lists to arrays
        self.states_per_second = np.array(self.states_per_second, dtype=np.float64)
        self.mean_q_values = np.array(self.mean_q_values, dtype=np.float64)
        self.mean_loss = np.array(self.mean_loss, dtype=np.float64)
        self.epsilons = np.array(self.epsilons, dtype=np.float64)
        self.test_mean_episode_length = np.array(self.test_mean_episode_length, dtype=np.float64)
        self.test_mean_episode_return = np.array(self.test_mean_episode_return, dtype=np.float64)

        # Create one output dictionary
        output = {
            "states_per_second": self.states_per_second,
            "mean_q_values": self.mean_q_values,
            "mean_loss": self.mean_loss,
            "epsilons": self.epsilons,
            "test_mean_episode_length": self.test_mean_episode_length,
            "test_mean_episode_return": self.test_mean_episode_return,
            "max_memory_consumption": self.max_memory_consumption,
            "total_runtime": self.total_runtime,
            "number_of_updates": self.number_of_updates
        }

        # Write output to disk
        with open(f"{path}/logging.pkl", "wb") as output_file:
            pickle.dump(output, output_file)

def average_runs(path: str, run_names: list[str], output_path: str):
    """
    Average (and get the Standard Deviation of) the results of all runs listed in run_names. 
    Since all runs are run with the same hyperparameters, they have logging readings at the same timesteps.

    Inputs:
    - str path: Path where all run folders are.
    - list[str] run_names: Names of the folders of all runs.
    - str output_path: Path to the folder, where the averaged output is written to.
    """
    # Train States
    states_per_second = []
    mean_q_values = []
    mean_loss = []

    # Test States
    test_mean_episode_length = []
    test_mean_episode_return = []

    # Overall states
    max_memory_consumption = []
    total_runtime = []
    number_of_updates = []

    # Itereate all files
    for i, run_name in enumerate(run_names):
        # Read logging file
        with open(f"{path}/{run_name}/logging.pkl","rb") as logging_file:
            logging_results = pickle.load(logging_file)

        # Only extract the steps on the first logging file
        # -> Since all runs are with the same hyperparameters, the steps at which results are logged are the same
        if i == 0:
            states_per_second_steps = logging_results["states_per_second"][:,0]
            mean_q_values_steps = logging_results["mean_q_values"][:,0]
            mean_loss_steps = logging_results["mean_loss"][:,0]
            test_mean_episode_length_steps = logging_results["test_mean_episode_length"][:,0]
            test_mean_episode_return_steps = logging_results["test_mean_episode_return"][:,0]

        # Create lists with the per run results
        states_per_second.append(logging_results["states_per_second"][:,1])
        mean_q_values.append(logging_results["mean_q_values"][:,1])
        mean_loss.append(logging_results["mean_loss"][:,1])
        test_mean_episode_length.append(logging_results["test_mean_episode_length"][:,1])
        test_mean_episode_return.append(logging_results["test_mean_episode_return"][:,1])
        max_memory_consumption.append(logging_results["max_memory_consumption"])
        total_runtime.append(logging_results["total_runtime"])
        number_of_updates.append(logging_results["number_of_updates"])

    # Average the results and turn them back into (step, value) arrays
    mean_states_per_second = np.stack([states_per_second_steps, np.stack(states_per_second).mean(axis=0)]).transpose()
    mean_mean_q_values = np.stack([mean_q_values_steps, np.stack(mean_q_values).mean(axis=0)]).transpose()
    mean_mean_loss = np.stack([mean_loss_steps, np.stack(mean_loss).mean(axis=0)]).transpose()
    mean_test_mean_episode_length = np.stack([test_mean_episode_length_steps, np.stack(test_mean_episode_length).mean(axis=0)]).transpose()
    mean_test_mean_episode_return = np.stack([test_mean_episode_return_steps, np.stack(test_mean_episode_return).mean(axis=0)]).transpose()

    # Get the Standard Deviation of the results and turn them back into (step, value) arrays
    std_states_per_second = np.stack([states_per_second_steps, np.stack(states_per_second).std(axis=0)]).transpose()
    std_mean_q_values = np.stack([mean_q_values_steps, np.stack(mean_q_values).std(axis=0)]).transpose()
    std_mean_loss = np.stack([mean_loss_steps, np.stack(mean_loss).std(axis=0)]).transpose()
    std_test_mean_episode_length = np.stack([test_mean_episode_length_steps, np.stack(test_mean_episode_length).std(axis=0)]).transpose()
    std_test_mean_episode_return = np.stack([test_mean_episode_return_steps, np.stack(test_mean_episode_return).std(axis=0)]).transpose()

    # Epsilons are the same for all runs
    epsilons = logging_results["epsilons"]

    # Average the results
    mean_max_memory_consumption = np.array(max_memory_consumption).mean().item()
    mean_total_runtime = np.array(total_runtime).mean().item()
    mean_number_of_updates = np.array(number_of_updates).mean().item()

    # Get the Standard Deviation of the results
    std_max_memory_consumption = np.array(max_memory_consumption).std().item()
    std_total_runtime = np.array(total_runtime).std().item()
    std_number_of_updates = np.array(number_of_updates).std().item()

    # Create one output dictionary
    output = {
        "states_per_second": (mean_states_per_second, std_states_per_second),
        "mean_q_values": (mean_mean_q_values, std_mean_q_values),
        "mean_loss": (mean_mean_loss, std_mean_loss),
        "epsilons": epsilons,
        "test_mean_episode_length": (mean_test_mean_episode_length, std_test_mean_episode_length),
        "test_mean_episode_return": (mean_test_mean_episode_return, std_test_mean_episode_return),
        "max_memory_consumption": (mean_max_memory_consumption, std_max_memory_consumption),
        "total_runtime": (mean_total_runtime, std_total_runtime),
        "number_of_updates": (mean_number_of_updates, std_number_of_updates)
    }

    # Write output to disk
    with open(f"{output_path}/logging.pkl", "wb") as output_file:
        pickle.dump(output, output_file)
