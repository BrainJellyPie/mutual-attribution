# Mutual attribution

Mutual attribution explains the predictions of a closed model by its training examples. It uses the outputs of a few models, each trained on a random half of the training examples, and estimates one symmetric affinity from all pairs of training examples. This repository contains the code of the method and of all experiments.

## Example

```python
import sys
sys.path.insert(0, "src")
import mutual_attribution

# X, y:  inputs and labels (0 or 1) of the training examples
# Xe:    inputs of the new points
# A:     A[m, i] is 1 if model m was trained with example i
# F, Fe: outputs (log odds) of the models at the training examples and at the new points
T = mutual_attribution.attribute(X, y, Xe, A, F, Fe, kind="network")

# T[i, j]: pull of training example i on the output at new point j
```

For numerical outcomes, use `task="regression"`.

## Installation

```
python3 -m pip install -r requirements.txt
sh get_libraries.sh
```

Python 3 is required. The script `get_libraries.sh` installs TRAK (https://github.com/MadryLab/trak) and tree_influence (https://github.com/jjbrophy47/tree_influence) in the folder `ext`. Both are needed only for the comparison with these methods, and tree_influence needs a C compiler. The script uses `curl` and `tar`.

## Experiments

Run all commands in this folder.

```
sh run_all.sh                 # all experiments
python3 -B src/comparison.py  # one experiment
```

Every experiment writes its numerical results to the folder `results`. The experiments `balance`, `permutations`, `recovered_strengths` and `stabilizing_term` read the measurements of `influence`, and `balance` also reads those of `precise_measurement`. The public datasets are downloaded to the folder `data` at the first use.

| Module | Content |
|---|---|
| `mutual_attribution.py` | strengths, candidate affinities, shared affinity, residual part |
| `learners.py`, `data.py`, `subsets.py` | learning algorithms, datasets, outputs of models trained on random halves |
| `influence.py`, `precise_measurement.py`, `balance.py`, `permutations.py` | mutual influence of training examples |
| `recovered_strengths.py`, `stabilizing_term.py`, `propositions.py` | strengths from pulls, numerical examples of the propositions |
| `comparison.py`, `competing_methods.py`, `internal_information.py` | comparison of attribution methods |
| `variants.py`, `self_effect.py`, `training_errors.py` | variants of the method |
| `sample_sizes.py` | number of models and of training examples |
| `images_texts_networks.py`, `convolutional.py`, `language_model.py`, `language_model_gradients.py` | images, texts and types of network |
| `balance_other_data.py`, `regression.py`, `groups.py` | images, texts, regression and groups |
| `fields.py`, `removal.py` | fields, house values and removal of examples |
| `results.py` | folders, reading and writing of results |
