"""
Central configuration of the PQN web visualization.

Everything that is meant to be tweaked lives in this file. It is read by the Python server and the relevant
parts are sent to the browser via /api/config, so a change here only needs a restart of launch_web_vis.py
(and a browser reload).
"""

# =====================================================================================================================
# Server
# =====================================================================================================================
HOST = "0.0.0.0"            # 0.0.0.0 so the page is reachable from outside the docker container (publish the port!)
PORT = 8000
OPEN_BROWSER = False        # Try to open a browser tab on launch (only useful when not running inside docker)


# =====================================================================================================================
# Page "PQN Algorithm" (core/pqn_vis.py)
# =====================================================================================================================
# Hyperparameters handed to Vis_PQN(num_envs, timesteps, num_epochs, num_minibatches).
# Choose them so the visualization fits your screen: on a FullHD screen 4 envs x 6 steps fit without scrolling,
# more envs make the stages scroll vertically, more steps make them scroll horizontally.
VIS_NUM_ENVS = 4
VIS_TIMESTEPS = 6
VIS_NUM_EPOCHS = 2
VIS_NUM_MINIBATCHES = 4

# Optional attribute overrides applied to the Vis_PQN instance right after construction (before training starts).
# Example: Vis_PQN decays epsilon over 20% of 100k steps, i.e. for the first hundreds of visualized episodes nearly
# every action is random. {"epsilon_decay": 0.002} makes epsilon reach its minimum after 200 states.
VIS_OVERRIDES = {}

# Geometry of the stage drawings (pixels). The distance between the s/a/r blocks is computed automatically from the
# available width (between min_gap and max_gap); if it does not fit, the stage scrolls.
LAYOUT = {
    "box_width": 42,            # Width of the small s / a / r / R blocks
    "box_height": 30,           # Height of the small blocks
    "min_gap": 7,               # Minimum space between two blocks of the chain
    "max_gap": 34,              # Maximum space between two blocks of the chain
    "open_gap": 24,             # Space between the blocks inside the opened (big) box
    "choice_width": 74,         # Width of the "Greedy" / "Random" blocks
    "row_height": 100,          # Height of one environment row
    "env_label_width": 64,      # Width of the "Env i" label column
    "sample_row_height": 40,    # Training stage: height of one (s, a, R) sample row
    "minibatch_height": 60,     # Training stage: height of one minibatch block
    "minibatch_gap": 26,        # Training stage: vertical space between minibatch blocks
}

# Animation speed (ms) of a normal step and the total duration targeted by the timelapses of the skip buttons.
ANIMATION_MS = 520
TIMELAPSE = {
    "skip_stage_ms": 3200,      # Approximate total duration of a "Skip Stage" timelapse
    "skip_episode_ms": 7000,    # Approximate total duration of a "Skip Episode" timelapse
    "min_step_ms": 28,          # Fastest pace of a timelapse step
    "max_step_ms": 220,         # Slowest pace of a timelapse step
}

# Citation shown above the algorithm (shown as is).
CITATION = {
    "title": "Visualization of the PQN Algorithm",
    "text": 'Gallici et al., 2025, "Simplifying Deep Temporal Difference Learning", in 13th International '
            'Conference on Learning Representations (ICLR 2025)',
    "url": "https://openreview.net/forum?id=7IzeL0kflu",
}

# The algorithm printout. Each line is (indentation level, LaTeX text). Text mode supports \textbf{..}, \textit{..},
# \emph{..} and inline math in $..$ (rendered with KaTeX). Lines are numbered automatically starting at 1.
ALGORITHM_TITLE = r"\textbf{Algorithm 1} PQN with $\lambda$-returns"
ALGORITHM_LINES = [
    (0, r"$\phi \leftarrow$ initialise regularised $Q$-network parameters"),
    (0, r"$s_1 \sim P_1,\ t \leftarrow 1$"),
    (0, r"\textbf{for} \textit{each episode} \textbf{do}"),
    (1, r"\textbf{for} \textit{each} $i \in \{1, 2, \ldots I\}$ \textit{(in parallel)} \textbf{do}"),
    (2, r"$a_{i,t} \sim \pi_{\mathrm{Explore}}(s_{i,t})$, (e.g. $\epsilon$-greedy)"),
    (2, r"$r_{i,t} \sim P_R(s_{i,t}, a_{i,t})\ s_{i,t+1} \sim P_S(s_{i,t}, a_{i,t})$,"),
    (2, r"$t \leftarrow t + 1$,"),
    (1, r"\textbf{end for}"),
    (1, r"\textbf{if} $t \bmod T = 1$ \textbf{then}"),
    (2, r"calculate $R^{\lambda}_{i,t-1}$ to $R^{\lambda}_{i,t-T}$,"),
    (2, r"\textbf{for} \textit{number of epochs} \textbf{do}"),
    (3, r"\textbf{for} \textit{number of minibatches} \textbf{do}"),
    (4, r"draw minibatch $B$ of size $b \leq I \cdot T$ from $\{t-T, \ldots t-1\}$ and $\{1, \ldots I\}$"),
    (4, r"$\phi \leftarrow \phi - \frac{\alpha_t}{2b} \nabla_\phi \sum_{i,t \in B} (R^{\lambda}_{i,t} - Q_\phi(x_{i,t})^2$"),
    (3, r"\textbf{end for}"),
    (2, r"\textbf{end for}"),
    (1, r"\textbf{end if}"),
    (0, r"\textbf{end for}"),
]

# Which algorithm lines (1-based) are highlighted by the orange box in which (stage.phase) of the visualization.
ALGORITHM_HIGHLIGHT = {
    "explore.start": [3, 4],
    "explore.open": [4],
    "explore.query": [5],
    "explore.random": [5],
    "explore.action": [5],
    "explore.result": [6, 7],
    "explore.done": [8, 9],
    "lambda.start": [9, 10],
    "lambda.open": [10],
    "lambda.query": [10],
    "lambda.rnext": [10],
    "lambda.closed": [10],
    "train.ready": [11],
    "train.batches": [12, 13],
    "train.forward": [14],
    "train.select": [14],
    "train.loss": [14],
    "train.update": [14],
    "train.done": [15, 16, 17],
    "end": [18],
}

# Formula shown at the bottom of the lambda-return stage (KaTeX display math).
LAMBDA_FORMULA = (
    r"R^{\lambda}_{i,t} = \begin{cases} "
    r"r_{i,t} & \text{if } s_{i,t} \text{ is terminal} \\ "
    r"\max_{a'} Q_\phi(s_{i,T+1}, a') & \text{if } t = T + 1 \\ "
    r"r_{i,t} + \gamma \left[ \lambda R^{\lambda}_{i,t+1} + (1 - \lambda) \max_{a'} Q_\phi(s_{i,t+1}, a') \right] & \text{else}"
    r" \end{cases}"
)
# Formula shown at the bottom of the training stage.
TRAINING_FORMULA = r"\mathcal{L}(\phi) = \frac{1}{b} \sum_{(i,t) \in B} \left( R^{\lambda}_{i,t} - Q_\phi(s_{i,t}, a_{i,t}) \right)^2"


# =====================================================================================================================
# Page "Live Training & Results" (core/pqn_live.py, core/data_logger.py)
# =====================================================================================================================
# Sliders of the configurable hyperparameters of Live_PQN.train(timesteps, lambda_return, num_epochs).
SLIDERS = {
    "timesteps":     {"label": "Steps",   "min": 1, "max": 64, "step": 1,    "default": 32},
    "lambda_return": {"label": "λ",       "min": 0, "max": 1,  "step": 0.05, "default": 0.95},
    "num_epochs":    {"label": "Epochs", "min": 1, "max": 20, "step": 1,    "default": 10},
}

# Colors selectable with the color bubbles of the run list.
PALETTE = [
    "#F5B700",  # amber
    "#7DC243",  # green
    "#1FB2E8",  # sky
    "#0B2A6F",  # navy
    "#7B3FB5",  # purple
    "#EE6C2B",  # orange
    "#E0457B",  # pink
    "#16A394",  # teal
    "#8C6D46",  # brown
    "#6B7280",  # gray
]

# On/off switches of Live_PQN.train(..., use_layernorm), shown below the sliders.
SWITCHES = {
    "use_layernorm": {"label": "Layer Norm", "default": True},
}

# Opacity of the standard-deviation band (line plots) / bar (bar plots) of averaged precomputed runs.
STD_OPACITY = 0.2

LIVE_RUN_NAME = "PQN Run {n}"   # Display name of the runs started from the page ({n} counts up)
VIS_DATA_DIR = "vis_data"       # Folder (relative to application_root) with precomputed runs: <run_name>/logging.pkl
SAVE_LIVE_RUNS = False          # Also store finished live runs as <VIS_DATA_DIR>/<run name>/logging.pkl
POLL_INTERVAL_MS = 400          # How often the page asks the server for new live results
