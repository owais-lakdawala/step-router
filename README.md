step-router
===========

MSc dissertation code (University of Surrey, 2026). The question: inside an LLM agent, which steps can go to a small open model and which need the frontier API, if you want to cut cost without losing task success?

Approach:
- log agent runs where every step is executed on both models, and record whether each one got the step right
- train a cheap classifier (TF-IDF on the step instruction + tool + a few counters, logistic regression) to predict "small model will get this step right"
- send a step to the small model when that probability is above a threshold, otherwise to the large one
- replay the held-out traces at many thresholds and read off cost per task vs task success

A task only counts as a success if all of its steps succeed, so one bad routing decision late in a task costs the whole task. That is why the router has to be fairly conservative.

Run it on toy data:

    pip install -r requirements.txt
    mkdir -p data
    python make_toy_traces.py --tasks 800 > data/traces.csv
    python train_and_sweep.py data/traces.csv
    pytest

The real traces came from paid API runs and are not included. The toy generator reproduces their columns and the rough pattern (short tool calls are easy, long synthesis steps are hard), so the numbers it gives are only useful for checking the code.

Notes:
- train/test split is by task, never by step
- `--large-cost` sets the price ratio; 12x is roughly what I saw between the two models I used, change it for yours
- logistic regression did about as well as a gradient boosted model here and is far easier to inspect, so it stayed
