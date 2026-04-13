#!/usr/bin/env bash
# Exit on error
set -o errexit

# 1. Install CPU versions of PyTorch to save massive amounts of disk space and RAM on cloud platforms
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 2. Install all requirements
pip install -r requirements.txt

# 3. Replace opencv-python with opencv-python-headless
# standard opencv-python relies on libGL.so.1 which is often missing in server environments like Render/Heroku
pip uninstall -y opencv-python
pip install opencv-python-headless
