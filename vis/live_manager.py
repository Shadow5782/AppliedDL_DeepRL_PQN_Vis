"""
Runs for the page "Live Training & Results":
- saved runs: <application_root>/<VIS_DATA_DIR>/<run_name>/logging.pkl written by core/data_logger.py
- live runs: started from the page, executed by vis/live_worker.py in a separate process
"""
import atexit
import multiprocessing as mp
import os
import pickle
import queue as queue_module
import threading
import time

import numpy as np

from . import config
from .live_worker import run_training

SERIES_KEYS = ["test_mean_episode_length", "test_mean_episode_return", "states_per_second", "mean_q_values", "mean_loss",
               "epsilons"]
SCALAR_KEYS = ["max_memory_consumption", "total_runtime", "number_of_updates"]


def _is_mean_std(value):
    """average_runs() stores (mean, std) tuples, single runs store the plain value."""
    return isinstance(value, tuple) and len(value) == 2


def _series(value):
    """
    (N, 2) [step, value] array                    -> ([[step, value], ...], None)
    ((N, 2) mean array, (N, 2) std array) tuple   -> ([[step, mean], ...], [std, ...])
    Robust against empty / malformed arrays.
    """
    std = None
    if _is_mean_std(value):
        value, std = value
    try:
        a = np.asarray(value, dtype=np.float64)
    except Exception:
        return [], None
    if a.ndim != 2 or a.shape[0] == 0 or a.shape[1] < 2:
        return [], None
    a = a[:, :2]
    if std is not None:
        try:
            s = np.asarray(std, dtype=np.float64)
            s = s[:, 1] if s.ndim == 2 and s.shape[1] >= 2 else s.reshape(-1)
            if s.shape[0] != a.shape[0]:
                raise ValueError("length mismatch")
            a = np.concatenate([a, s[:, None]], axis=1)       # columns: step, mean, std
        except Exception:
            std = None
    # Files written by the old DataLogger stored the test metrics as [value, step]: the step column is the
    # monotonically increasing one, so swap the columns if only the second one is monotonic.
    if a.shape[0] > 2:
        mono0 = bool(np.all(np.diff(a[:, 0]) >= 0))
        mono1 = bool(np.all(np.diff(a[:, 1]) >= 0))
        if mono1 and not mono0:
            a[:, :2] = a[:, 1::-1].copy()
    a = a[np.isfinite(a).all(axis=1)]
    a = np.round(a, 6)
    if std is None:
        return a[:, :2].tolist(), None
    return a[:, :2].tolist(), a[:, 2].tolist()


def _scalar(value):
    """Plain number -> (value, None); (mean, std) tuple -> (mean, std)."""
    def num(x):
        try:
            v = float(np.asarray(x).reshape(-1)[0])
            return v if np.isfinite(v) else None
        except Exception:
            return None
    if _is_mean_std(value):
        return num(value[0]), num(value[1])
    return num(value), None


class LiveRun:
    def __init__(self, run_id, name, params):
        self.id = run_id
        self.name = name
        self.params = params
        self.status = "starting"     # starting -> running -> done | error
        self.events = []             # [{"step": int, "results": {...}}, ...]
        self.total_timesteps = None
        self.device = None
        self.error = None
        self.started = time.time()
        self.process = None

    def summary(self, since=0):
        return {
            "id": self.id,
            "name": self.name,
            "kind": "live",
            "params": self.params,
            "status": self.status,
            "total_timesteps": self.total_timesteps,
            "device": self.device,
            "error": self.error,
            "events": self.events[since:],
            "cursor": len(self.events),
        }


class LiveManager:
    def __init__(self, root: str):
        self.root = root
        self.data_dir = os.path.join(root, config.VIS_DATA_DIR)
        self.lock = threading.Lock()
        self.runs = []
        self.counter = 0
        self.ctx = mp.get_context("spawn")
        self._saved_cache = {}       # folder -> (mtime, data)
        atexit.register(self.shutdown)

    # ----------------------------------------------------------------------------------------------------------- saved
    def saved_runs(self):
        result = []
        if not os.path.isdir(self.data_dir):
            return result
        for folder in sorted(os.listdir(self.data_dir), key=str.lower):
            path = os.path.join(self.data_dir, folder, "logging.pkl")
            if not os.path.isfile(path):
                continue
            mtime = os.path.getmtime(path)
            cached = self._saved_cache.get(folder)
            if cached and cached[0] == mtime:
                result.append(cached[1])
                continue
            try:
                with open(path, "rb") as f:
                    raw = pickle.load(f)
                series, series_std, scalars, scalars_std = {}, {}, {}, {}
                for k in SERIES_KEYS:
                    series[k], std = _series(raw.get(k, []))
                    if std is not None:
                        series_std[k] = std
                for k in SCALAR_KEYS:
                    scalars[k], std = _scalar(raw.get(k))
                    if std is not None:
                        scalars_std[k] = std
                entry = {
                    "id": f"saved:{folder}",
                    "name": folder,
                    "kind": "saved",
                    "status": "done",
                    "series": series,
                    "series_std": series_std,       # Only for averaged runs (average_runs)
                    "scalars": scalars,
                    "scalars_std": scalars_std,
                }
            except Exception as exc:
                entry = {"id": f"saved:{folder}", "name": folder, "kind": "saved", "status": "error",
                         "error": f"Could not read {path}: {exc}", "series": {}, "scalars": {},
                         "series_std": {}, "scalars_std": {}}
            self._saved_cache[folder] = (mtime, entry)
            result.append(entry)
        return result

    # ------------------------------------------------------------------------------------------------------------ live
    def all_runs(self):
        with self.lock:
            live = [r.summary() for r in self.runs]
        return {"saved": self.saved_runs(), "live": live, "active": self.active_id()}

    def active_id(self):
        for r in self.runs:
            if r.status in ("starting", "running"):
                return r.id
        return None

    def start(self, params):
        with self.lock:
            if self.active_id() is not None:
                raise RuntimeError("A training run is already in progress")
            clean = {}
            for key, spec in config.SLIDERS.items():
                value = float(params.get(key, spec["default"]))
                value = min(max(value, spec["min"]), spec["max"])
                clean[key] = int(round(value)) if key in ("timesteps", "num_epochs") else round(value, 6)
            for key, spec in config.SWITCHES.items():
                clean[key] = bool(params.get(key, spec["default"]))
            self.counter += 1
            name = config.LIVE_RUN_NAME.format(n=self.counter)
            run = LiveRun(f"live:{self.counter}", name, clean)
            save_dir = None
            if config.SAVE_LIVE_RUNS:
                stamp = time.strftime("%Y-%m-%d %H-%M-%S")
                save_dir = os.path.join(self.data_dir, f"{name} ({stamp})")
            q = self.ctx.Queue()
            proc = self.ctx.Process(target=run_training, args=(q, self.root, clean, save_dir), name=name)
            proc.start()
            run.process = proc
            self.runs.append(run)
        threading.Thread(target=self._pump, args=(run, q), daemon=True).start()
        return run.summary()

    def _pump(self, run, q):
        """Move the messages of the training process into the run (runs in a background thread)."""
        while True:
            try:
                kind, payload = q.get(timeout=0.5)
            except queue_module.Empty:
                if not run.process.is_alive():
                    # Drain whatever is left, then give up
                    try:
                        kind, payload = q.get(timeout=1.0)
                    except queue_module.Empty:
                        with self.lock:
                            if run.status in ("starting", "running"):
                                run.status = "error"
                                run.error = f"Training process exited unexpectedly (exit code {run.process.exitcode})"
                        return
                else:
                    continue
            with self.lock:
                if kind == "meta":
                    run.status = "running"
                    run.total_timesteps = payload.get("total_timesteps")
                    run.device = payload.get("device")
                elif kind == "data":
                    run.events.append(payload)
                elif kind == "done":
                    run.status = "done"
                elif kind == "error":
                    run.status = "error"
                    run.error = payload
            if kind in ("done", "error"):
                run.process.join(timeout=5)
                return

    def poll(self, run_id, since):
        with self.lock:
            for r in self.runs:
                if r.id == run_id:
                    return r.summary(since)
        raise KeyError(run_id)

    def shutdown(self):
        for r in self.runs:
            if r.process is not None and r.process.is_alive():
                r.process.terminate()
