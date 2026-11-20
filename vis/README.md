# PQN web visualization

**IMPORTANT: All files in this folder were generated with AI (Claude Opus 5.5 Thinking High). See the prompt and the files used for generation in the /AppliedDL_DeepRL_PQN_Vis/vis_planning/ -folder**

Two pages served by a small Python web server:

| Page | Data source | What it does |
|---|---|---|
| **PQN Algorithm** (`/pqn`) | `core/pqn_vis.py` | Step-by-step execution of PQN: Exploration → λ-Return → Training, with the matching algorithm line highlighted |
| **Live Training & Results** (`/live`) | `core/pqn_live.py`, `vis_data/*/logging.pkl` | Run PQN with chosen hyperparameters and compare it live with precomputed runs |

## Start

```bash
python launch_web_vis.py            # → http://localhost:8000
python launch_web_vis.py --port 8080
```

In Docker, publish the port: `docker run --gpus all -p 8000:8000 -v $(pwd):/application_root ... python /application_root/launch_web_vis.py`.
The server listens on `0.0.0.0` so it is reachable from the host.

## Configuration: `vis/config.py`

Everything adjustable is in one file: port, the Vis_PQN hyperparameters (`VIS_NUM_ENVS`, `VIS_TIMESTEPS`, `VIS_NUM_EPOCHS`,
`VIS_NUM_MINIBATCHES`), block sizes and spacing, animation and timelapse speeds, the citation, the **LaTeX of the algorithm**
(`ALGORITHM_LINES`), which lines are highlighted in which step (`ALGORITHM_HIGHLIGHT`), the λ-return and loss formulas, the
slider ranges (`SLIDERS`), the 10 run colors (`PALETTE`) and the `vis_data` folder. Restart the launcher after changes.

On a FullHD screen 4 envs × 6 steps fit without scrolling. More environments make the stages scroll vertically and more steps make them scroll horizontally.
The timeline and formulas at the bottom stay fixed.

## How it works

```
launch_web_vis.py
vis/
  config.py         all settings
  server.py         ThreadingHTTPServer: static files + JSON API
  vis_session.py    wraps the Vis_PQN generator: one yield per /api/vis/next, frames kept server-side (PNG on hover)
  live_manager.py   saved runs (pickle → JSON) and live runs
  live_worker.py    entry point of the training process (multiprocessing "spawn")
  static/           pqn.html, live.html, css/, js/ (vanilla ES modules), vendor/katex (offline LaTeX)
```

* **PQN Algorithm:** the browser requests one datablock at a time and decides which sub-step to show (e.g. one
  `Exploration_Datablock` is revealed over 5 clicks). It looks one block ahead to tell whether another minibatch or epoch follows.
  Reloading the page creates a fresh `Vis_PQN`.
* **Live training** runs `Live_PQN.train()` in a **separate spawned process**. `psutil` in `PeakMemoryTracker` therefore
  measures only the training process, and the CUDA peak statistics are per process too. Results are streamed through a
  `multiprocessing.Queue` and polled by the page. A run keeps going when you switch tabs; the page resumes showing it when you come back.
  Set `SAVE_LIVE_RUNS = True` to also store finished runs as `vis_data/<name>/logging.pkl`.
* **Saved runs** are read from `vis_data/<run_name>/logging.pkl`, and the folder name is used as the display name. Use "↻ rescan" in the
  run list to pick up new folders without a restart.
