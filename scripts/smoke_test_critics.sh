#!/bin/bash

# Stop immediately if any training command fails.
set -e
# Test every critic using a short training session.
for critic in standard attention uniform matched_mlp
do
