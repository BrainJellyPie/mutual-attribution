#!/bin/sh
# Runs all experiments. Usage: sh run_all.sh
set -e
cd "$(dirname "$0")"
[ -d ext/tree_influence/build ] || sh get_libraries.sh
for module in propositions influence precise_measurement balance permutations recovered_strengths \
    stabilizing_term fields comparison variants self_effect training_errors sample_sizes \
    images_texts_networks language_model language_model_gradients regression balance_other_data \
    removal groups; do
    python3 -B "src/$module.py"
done
