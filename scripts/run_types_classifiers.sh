#!/bin/bash

# The idea here is ton run three python codes iteratively
python3 runs/classification/run_regular_classifiers.py
python3 runs/classification/run_partsym_classifiers.py
python3 runs/classification/run_fullsym_classifiers.py

# What is the command to make an sh file executable?
# chmod +x <filename>.sh