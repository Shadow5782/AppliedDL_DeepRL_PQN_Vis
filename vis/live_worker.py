"""
Entry point of the separate training process used by the page "Live Training & Results".

Live_PQN runs in its own (spawned) process, so the PeakMemoryTracker inside pqn_live.py (psutil RSS of os.getpid()
and torch.cuda peak stats) only measures the training itself and not the web server.
Results are sent back to the server through a multiprocessing queue.
"""
import os
import sys
import traceback


def _to_python(value):
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return value
    return float(value)


def run_training(queue, root: str, params: dict, save_dir):
    """
    Inputs:
    - multiprocessing.Queue queue: Channel to the server. Messages are tuples (kind, payload).
    - str root: application_root (so `core` can be imported).
    - dict params: {"timesteps": int, "lambda_return": float, "num_epochs": int, "use_layernorm": bool}
    - str | None save_dir: If given, the results are also stored as <save_dir>/logging.pkl via the DataLogger.
    """
    try:
        if root not in sys.path:
            sys.path.insert(0, root)
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

        from core.pqn_live import Live_PQN

        pqn = Live_PQN()
        queue.put(("meta", {
            "total_timesteps": int(pqn.total_timesteps),
            "num_envs": int(pqn.num_envs),
            "device": str(pqn.device),
            "pid": os.getpid(),
        }))

        logger = None
        if save_dir:
            from core.data_logger import DataLogger
            logger = DataLogger()

        train = pqn.train(int(params["timesteps"]), float(params["lambda_return"]), int(params["num_epochs"]),
                          bool(params["use_layernorm"]))
        for result in train:
            step = int(result.current_step)
            values = {key: _to_python(val) for key, val in result.results.items()}
            queue.put(("data", {"step": step, "results": values}))

            if logger is not None:
                for key, val in values.items():
                    if key == "max_memory_consumption":
                        logger.track_max_memory_consumption(val)
                    elif key == "total_runtime":
                        logger.total_runtime = val
                    elif key == "number_of_updates":
                        logger.number_of_updates = val
                    elif hasattr(logger, f"track_{key}"):
                        getattr(logger, f"track_{key}")(val, step)

        if logger is not None:
            os.makedirs(save_dir, exist_ok=True)
            logger.store_results(save_dir)

        queue.put(("done", {}))
    except BaseException:  # noqa: B902 - report everything to the page
        queue.put(("error", traceback.format_exc()))
