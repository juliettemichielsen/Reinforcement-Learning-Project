#!/bin/bash

# Stop if a training run fails.
set -e
# Use the device provided in the terminal command.
DEVICE=${1:-cpu}
# Allow the training budget to be configured.
ITERATIONS=${2:-50}
