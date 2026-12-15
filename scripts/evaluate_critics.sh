#!/bin/bash

# Stop if an evaluation command fails.
set -e
# Evaluate each trained model on the development scenarios.
for seed in 0 1 2
do
    for critic in standard attention uniform matched_mlp
    do
 RUN_NAME="${critic}_open_r4_s${seed}"
echo "Evaluating: $RUN_NAME"

        # Use the existing scenario database evaluation pipeline.
        python -m experiments.database.run \
            --who "$RUN_NAME" \
            --split dev \
            --env open \
            --robots 4 \
            --sample 30 \
            --episodes 20
  done
done
# Evaluate each trained architecture and random seed.
for seed in 0 1 2
do
    for model in standard attention uniform matched_mlp
    do

        RUN_NAME="${model}_open_r4_s${seed}"

        # Verify that the trained policy exists.
        if [ ! -f "runs/${RUN_NAME}/policy.pt" ]; then
            echo "Missing checkpoint: ${RUN_NAME}"
            exit 1
        fi

        # Evaluate the policy across all three environments.
        for environment in open doorway corner
        do

            # Evaluate both the original and larger team sizes.
            for robots in 4 8
            do
             OUT="results/generalization/${RUN_NAME}"
                OUT="${OUT}/${environment}_r${robots}"

                echo "Evaluating ${RUN_NAME}"
                echo "Environment: ${environment}"
                echo "Robots: ${robots}"

                # Keep the output of each experiment separate.
                python -m experiments.database.run \
                    --who "$RUN_NAME" \
                    --split heldout \
                    --env "$environment" \
                    --robots "$robots" \
                    --sample "$SAMPLE" \
                    --episodes "$EPISODES" \
                    --device "$DEVICE" \
                    --out "$OUT"
                     # Check that the evaluation actually produced results.
                test -s "${OUT}/summary.csv"

            done
        done
    done
done

echo "Generalization evaluations completed."

