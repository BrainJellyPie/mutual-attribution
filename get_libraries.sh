#!/bin/sh
# Installs TRAK and tree_influence in the folder ext. Each library has its own license.
set -e
cd "$(dirname "$0")"
mkdir -p ext/trak ext/tree_influence
cd ext
curl -fsSL https://github.com/MadryLab/trak/archive/35f8446.tar.gz | tar xz --strip-components 1 -C trak
curl -fsSL https://github.com/jjbrophy47/tree_influence/archive/a325794.tar.gz | tar xz --strip-components 1 -C tree_influence
cd tree_influence
python3 setup.py build_ext --inplace
