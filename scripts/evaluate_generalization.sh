#!/bin/bash

# Stop immediately if an evaluation fails.
set -e

# Use CPU unless another device is specified.
DEVICE=${1:-cpu}

# Use a fixed evaluation budget across architectures.
SAMPLE=${2:-30}
EPISODES=${3:-20}
