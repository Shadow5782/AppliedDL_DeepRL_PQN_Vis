# Applied Deep Learning: Deep RL - PQN Visualization

This repository contains the code for the presentation about the resarch paper "Simplifying Deep Temporal Difference Learning" in the Applied Deep Learning Module in the Master Artificial Intelligence at Technische Hochschule Ingolstadt.

The PQN algorithm (and the DQN algorithm) can be run with different hyperparameters on the CartPole example (see **Training** below), and a web-visualization of the PQN algorithm with a live training interface can be launched (see **Visualization** below).

This presentation is by Johannes Geier.

![Example Image](/vis/ExampleImage.png "Example Of the PQN Web Visualization")

The corresponding paper by Matteo Gallici, Mattie Fellows, Benjamin Ellis, Bartomeu Pou, Ivan Masmitja, Jakob Nicolaus Foerster, and Mario Martin can be found here:

**Gallici et al., 2025, "Simplifying Deep Temporal Difference Learning", in 13th International Conference on Learning Representations (ICLR 2025)**
https://openreview.net/forum?id=7IzeL0kflu, https://iclr.cc/virtual/2025/poster/30831, https://arxiv.org/abs/2407.04811

**Note regarding the usage of Artificial Intelligence:** Generative AI was used to produce the web application in this repository. All code in the */vis*-folder is AI-generated and only verified by a human. Claude Opus 5.5 with Thinking High was used. The prompt and corresponding material to the prompt can be found in the folder */vis_planning*. All other code was written by hand. 

## Installation

First create the docker image with the following command. Run this from the root of this repository:

```
docker build -f docker/Dockerfile -t pqn_vis_img .
```

Then run the container with the command below.

If you want to run only on CPU, use:
```
docker run -it -w /app --name pqn_vis -p 8000:8000 -p 6006:6006 pqn_vis_img bash
```

If you want to run with CUDA, use:
```
docker run -it --gpus all -w /app --name pqn_vis -p 8000:8000 -p 6006:6006 pqn_vis_img bash
```
Add the `--rm`-flag if the container should be non persistent.

From the bash in the container, the commands specified in section Usage can be run. 

**Important:** If you bind tensorboard or the web-visualization to other ports, the forwarded ports in the command above need to be changed.

## Usage

This repository provides two main programs: **Training** and **Visualization**. 

### Training

A PQN or a DQN algorithm can be run on the Gymnasium CartPoleV1 environment with different hyperparameter configurations.

The */config*-folder holds two example configuration files, one for PQN and one for DQN, with all changeable hyperparameters explained. 

**Important:** The layout of a config file is different based on the algorithm (DQN or PQN).

To run a training with a config-file, run the *main.py* file on the docker container:
```
python main.py --config <path_to_config_file>
```

The results of a training will be stored under the configured *RUN_NAME* in a folder */runs* created in the root directory of this repo. Also a copy of your config file will be stored there.

Different logging modalities are available and can be configured in the config-file:

| Mode | Explanation |
|---|---|
| "None" | No logging is performed. |
| "tensorboard" | Logging results are written to a tensorboard-file in the */runs* directory. Use `tensorbard --logdir runs --bind_all` on the docker container to host a tensorboard instance accessible over `localhost:6006`, and view the results in your browser. |
| "disk" | The results are logged in a pickle-file in the */runs* directory. The results of all runs configured for one exectuion of the script (See *NUM_RUNS* in the config-file) are then averaged and written in the */vis_data*-folder (Will be automatically created if missing). These results can then be loaded via the web-visualization.

### Visualization

The visualization consists of two parts: A step-by-step walkthrough of the PQN algorithm and a live training interface. To launch the visualization, run the *launch_web_vis.py* file on the docker container:
```
python launch_web_vis.py
```

The visualization is then accessible via the browser on `localhost:8000`.

You can also set a custom port via:
```
python launch_web_vis.py --port 8000
```
But note that this port must also be forwarded during the creation of the docker container, otherwise the visualization is not accessible.

In the visualiazation you can change between the two parts via the tabs in the header of the page.

## Procomputed Runs

The folder */vis_data* contains 8 precomputed runs for the visualization. These were computed with *main.py* and  the config-files present in each of the run-folders.
