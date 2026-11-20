"""
Launch the PQN web visualization.

    python launch_web_vis.py                 # http://localhost:8000
    python launch_web_vis.py --port 8080     # other port
    python launch_web_vis.py --open          # also open a browser tab (outside of docker)

Inside docker publish the port, e.g. `docker run --gpus all -p 8000:8000 ...`.
All settings (hyperparameters of the visualization, slider ranges, LaTeX, colors, ...) are in vis/config.py.
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))

# Headless rendering of the CartPole frames (pygame) must not try to open a window / audio device
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")


def main():
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    from vis import config
    from vis.server import run_server

    parser = argparse.ArgumentParser(description="PQN web visualization")
    parser.add_argument("--host", default=config.HOST, help=f"Interface to listen on (default {config.HOST})")
    parser.add_argument("--port", type=int, default=config.PORT, help=f"Port (default {config.PORT})")
    parser.add_argument("--open", action="store_true", help="Open the page in a browser")
    args = parser.parse_args()

    run_server(ROOT, host=args.host, port=args.port, open_browser=args.open or None)


if __name__ == "__main__":
    # The live training runs in a spawned process, so this guard is required.
    main()
