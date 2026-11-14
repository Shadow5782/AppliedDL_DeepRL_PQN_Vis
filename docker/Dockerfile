# Official PyTorch image (Ubuntu-based with CUDA 12.6)
FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

# Prevent interactive prompts during package installation
ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies for Gymnasium (Box2D, SDL/Pygame rendering, OpenGL, FFmpeg)
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    openssh-client \
    sudo \    
    build-essential \
    swig \
    cmake \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    libosmesa6-dev \
    libglfw3 \
    patchelf \
    xvfb \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements.txt from the repo root and install Python packages 
# (Remove the copied file after installation)
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt && rm /tmp/requirements.txt

# Use MuJoCo for Headless-Rendering (Requires libgl on the image -> Installed via apt-get install above)
ENV MUJOCO_GL=egl