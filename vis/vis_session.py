"""
Step-by-step session of the PQN algorithm for the page "PQN Algorithm".

Wraps the Vis_PQN generator (core/pqn_vis.py): every call of next_block() advances the generator by exactly one
yield and returns a JSON serializable dictionary. Rendered RGB frames are kept on the server and are fetched lazily by
the browser (only when the user hovers a state) as PNG images.
"""
import struct
import threading
import zlib

import numpy as np

from . import config


# ---------------------------------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------------------------------
def to_numpy(x):
    """Convert torch tensors / numpy arrays / python sequences to a numpy array (on the CPU)."""
    if hasattr(x, "detach"):
        x = x.detach().to("cpu").numpy()
    return np.asarray(x)


def to_list(x, decimals=6):
    """Convert to nested python lists. Floats are rounded, non-finite floats become None (valid JSON)."""
    a = to_numpy(x)
    if a.dtype == bool:
        return a.astype(np.int64).tolist()
    if np.issubdtype(a.dtype, np.integer):
        return a.tolist()
    a = np.round(a.astype(np.float64), decimals)
    if np.isfinite(a).all():
        return a.tolist()
    return np.where(np.isfinite(a), a, None).tolist()


def png_bytes(img: np.ndarray) -> bytes:
    """Minimal PNG encoder for an (H, W, 3) uint8 image (avoids extra dependencies)."""
    img = np.ascontiguousarray(img, dtype=np.uint8)
    h, w, _ = img.shape
    raw = np.concatenate([np.zeros((h, 1), dtype=np.uint8), img.reshape(h, w * 3)], axis=1).tobytes()

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6))
            + chunk(b"IEND", b""))


def downsample(frame) -> np.ndarray:
    """Halve the resolution of a rendered frame (600x400 -> 300x200 is plenty for the hover window)."""
    f = np.asarray(frame)
    if f.dtype != np.uint8:
        f = np.clip(f, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(f[::2, ::2, :3])


# ---------------------------------------------------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------------------------------------------------
class VisSession:
    """One running Vis_PQN generator (one browser tab at a time is assumed)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.vis = None
        self.gen = None
        self._reset_state()

    def _reset_state(self):
        self.finished = False
        self.episode = 0              # Counts exploration phases (1-based once started)
        self.prev_kind = None         # Kind of the previously yielded block
        self.explore_t = -1           # Timestep of the last exploration block
        self.lambda_t = None          # Timestep of the last lambda-return block
        self.epoch_indices = None     # Shuffled element indices of the current epoch
        self.minibatch_index = 0      # Index of the next minibatch within the epoch
        self.updates = 0              # Number of network updates so far
        self.frames = {}              # (episode, t, env) -> downsampled uint8 frame
        self.png_cache = {}

    # -----------------------------------------------------------------------------------------------------------------
    def reset(self):
        """Create a fresh Vis_PQN instance and generator. Returns the meta data of the run."""
        with self.lock:
            from core.pqn_vis import Vis_PQN  # Imported lazily: importing torch takes a moment

            if self.vis is not None:
                try:
                    self.vis.environment.close()
                except Exception:
                    pass
            self.vis = None
            self.gen = None
            vis = Vis_PQN(config.VIS_NUM_ENVS, config.VIS_TIMESTEPS, config.VIS_NUM_EPOCHS, config.VIS_NUM_MINIBATCHES)
            for key, value in config.VIS_OVERRIDES.items():
                setattr(vis, key, value)
            self.vis = vis
            self.gen = vis.train()
            self._reset_state()
            return self.meta()

    def meta(self):
        v = self.vis
        return {
            "num_envs": int(v.num_envs),
            "timesteps": int(v.timesteps),
            "num_epochs": int(v.num_epochs),
            "num_minibatches": int(v.num_minibatches),
            "minibatch_size": int(v.minibatch_size),
            "total_timesteps": int(v.total_timesteps),
            "gamma": float(v.gamma),
            "lambda_return": float(v.lambda_return),
            "epsilon_start": float(v.epsilon_start),
            "epsilon_end": float(v.epsilon_end),
            "epsilon_decay": float(v.epsilon_decay),
            "learning_rate": float(v.learning_rate),
            "num_obs": int(v.num_obs),
            "num_actions": int(v.num_actions),
            "hidden_size": int(v.hidden_size),
            "num_layers": int(v.num_layers),
            "activations": str(v.activations),
            "use_layernorm": bool(v.use_layernorm),
            "device": str(v.device),
        }

    # -----------------------------------------------------------------------------------------------------------------
    def next_block(self):
        """Advance the generator by one yield and return the serialized datablock."""
        with self.lock:
            if self.gen is None:
                raise RuntimeError("Session not initialised, call /api/vis/reset first")
            if self.finished:
                return {"type": "end"}
            try:
                block = next(self.gen)
            except StopIteration:
                self.finished = True
                return {"type": "end", "global_step": int(self.vis.global_step)}

            kind = type(block).__name__
            if kind == "Exploration_Datablock":
                out = self._exploration(block)
            elif kind == "LambdaReturn_Datablock":
                out = self._lambda(block)
            elif kind == "TrainingEpoch_Datablock":
                out = self._epoch(block)
            elif kind == "TrainingIteration_Datablock":
                out = self._iteration(block)
            else:
                raise RuntimeError(f"Unknown datablock {kind}")
            out["global_step"] = int(self.vis.global_step)
            out["epsilon"] = float(self.vis.epsilon)
            out["updates"] = self.updates
            self.prev_kind = out["type"]
            return out

    # -----------------------------------------------------------------------------------------------------------------
    def _exploration(self, b):
        v = self.vis
        if self.prev_kind != "exploration":
            # A new exploration phase starts -> new "episode" of the visualization
            self.episode += 1
            self.explore_t = -1
            # Only keep the frames of the current and the previous episode
            self.frames = {k: f for k, f in self.frames.items() if k[0] >= self.episode - 1}
            self.png_cache = {k: p for k, p in self.png_cache.items() if k[0] >= self.episode - 1}
        self.explore_t += 1
        t = self.explore_t

        for env, frame in enumerate(b.current_states_render):
            self.frames[(self.episode, t, env)] = downsample(frame)
        for env, frame in enumerate(b.next_states_render):
            self.frames[(self.episode, t + 1, env)] = downsample(frame)

        # The generator is paused right after the yield, so the storage tensors are consistent with this block
        return {
            "type": "exploration",
            "episode": self.episode,
            "t": t,
            "states": to_list(b.current_states),
            "q_values": to_list(b.q_values),
            "greedy_actions": to_list(b.q_value_actions),
            "random_actions": to_list(b.random_actions),
            "epsilon_used": float(b.current_epsilon),
            "actions": to_list(to_numpy(b.choosen_epsilon_greedy_action).astype(np.int64)),
            "source": to_list(to_numpy(b.source_of_choosen_action).astype(np.int64)),
            "rewards": to_list(b.rewards),
            "next_states": to_list(b.next_states),
            # 1 if s_t is the last observation of an episode (its action is ignored by the auto-reset)
            "done": to_list(v.dones[t]),
            # 1 if s_{t+1} is the last observation of an episode
            "next_done": to_list(v.next_done),
            # 1 if the episode terminated in this step (truncations excluded)
            "terminated": to_list(v.terminations[t]),
        }

    def _lambda(self, b):
        v = self.vis
        if self.prev_kind != "lambda":
            self.lambda_t = int(v.timesteps)
        self.lambda_t -= 1
        t = self.lambda_t
        is_last = t == v.timesteps - 1
        if is_last:
            continues = np.ones(v.num_envs)
        else:
            continues = 1.0 - to_numpy(v.dones[t + 1])
        return {
            "type": "lambda",
            "episode": self.episode,
            "t": t,
            "is_last": bool(is_last),
            "q_values": to_list(b.q_values),
            "max_q_values": to_list(b.max_q_values),
            "lambda": float(b.current_lambda),
            "gamma": float(v.gamma),
            "returns": to_list(b.returns),
            "terminated": to_list(v.terminations[t]),
            "episode_continues": to_list(continues),
        }

    def _epoch(self, b):
        self.epoch_indices = to_numpy(b.batch_indices).astype(np.int64).copy()
        self.minibatch_index = 0
        return {
            "type": "epoch",
            "episode": self.episode,
            "epoch": int(b.current_epoch),
            "observations": to_list(b.observation_list),
            "actions": to_list(to_numpy(b.actions_list).astype(np.int64)),
            "returns": to_list(b.returns_list),
            "batch_indices": to_list(self.epoch_indices),
            "dones": to_list(to_numpy(self.vis.dones).reshape(-1)),
            "minibatch_size": int(self.vis.minibatch_size),
            "num_minibatches": int(self.vis.num_minibatches),
        }

    def _iteration(self, b):
        # Empty minibatches are skipped by the generator; they can only occur at the end of an epoch,
        # so the yielded minibatches are always the first ones in order.
        k = self.minibatch_index
        self.minibatch_index += 1
        self.updates += 1
        mbs = int(self.vis.minibatch_size)
        indices = self.epoch_indices[k * mbs:(k + 1) * mbs] if self.epoch_indices is not None else []
        return {
            "type": "iteration",
            "episode": self.episode,
            "minibatch": k,
            "indices": to_list(indices),
            "states": to_list(b.batch_states),
            "actions": to_list(to_numpy(b.batch_actions).astype(np.int64)),
            "returns": to_list(b.batch_returns),
            "q_values": to_list(b.batch_q_values),
            "selected_q_values": to_list(b.batch_selected_q_values),
            "loss": float(b.loss),
        }

    # -----------------------------------------------------------------------------------------------------------------
    def render_png(self, episode, t, env):
        key = (episode, t, env)
        with self.lock:
            if key in self.png_cache:
                return self.png_cache[key]
            frame = self.frames.get(key)
        if frame is None:
            return None
        data = png_bytes(frame)
        with self.lock:
            self.png_cache[key] = data
        return data
