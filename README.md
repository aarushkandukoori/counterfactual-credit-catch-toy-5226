# Pixel Error Versus Counterfactual Credit in a Toy Catch Task

On synthetic catch episodes with corrupted frames, the demo compares each corrupted step's pixel error with its exact counterfactual credit for the drop in return, and sweeps how sparse that credit is as more frames are corrupted.

Inspired by Li et al., Counterfactual Debugging the World Model Transfer Gap (arXiv:2611.35226). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/counterfactual-credit-catch-toy-5226/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Random seeds per number of corrupted steps | 8 |
| Mean return gap, 4 corrupted steps (catches) | 0.0 |
| Mean return gap, 12 corrupted steps (catches) | 0.875 |
| Share of steps with nonzero credit, 4 corrupted | 0.0 |
| Share of steps with nonzero credit, 12 corrupted | 0.0729 |
| Credit share held by top 2 steps, 12 corrupted | 1.0 |
| Share of blackout steps with nonzero credit | 0.0926 |
| Share of static noise steps with nonzero credit | 0.1092 |
| Mean pixel error of blackout frames | 2.0 |
| Mean pixel error of static noise frames | 5.6132 |
| Rank correlation, pixel error vs absolute credit | 0.0148 |
| Max gap between credit sum and return gap | 0.0 |

- In this toy catch game, counterfactual credit was sparse. Across 2 to 12 corrupted steps (8 seeds each), the most steps with nonzero credit was 0.175 of corrupted steps (at 10 steps), and at 12 steps it was 0.073.
- When any step got credit, the top 2 steps held nearly all of it. The top 2 share was 1.000 in every setting with a gap, except 0.905 at 10 corrupted steps.
- Static frames had a much larger mean pixel error than blackout frames (5.6132 versus 2.0). Their rate of nonzero credit was only a little higher (0.1092 versus 0.0926).
- The rank correlation between pixel error and absolute credit over all corrupted steps was 0.015. So in this toy, pixel error barely tracked which frames mattered for the return gap.
- With 4 corrupted steps the mean return gap was 0.000, so no step received credit. Across all runs the credits summed exactly to the gap (max error 0.00e+00).

## Limits

- This is a toy illustration on synthetic data the code generates, with a fixed tracking policy and a tiny 9 column game. It is not the researcher's data, environment or models.
- Each setting uses only 8 seeds, so the numbers are noisy (for example the gap is not monotone in the number of corrupted steps).
- It does not test, reproduce or evaluate the paper's method. It only explores the idea on a small example, and the figure was drawn without text labels.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
