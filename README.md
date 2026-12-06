# MH6832: Portfolio optimization in a binomial market

## Where to run commands / 在哪里运行

This README is documentation, not an executable program. Do **not** paste its
English paragraphs, headings, Markdown fences, or `>` symbols into R, Python,
or a terminal. Copy only the command lines inside the `bash` blocks.

On macOS, run those commands in **Terminal**. In RStudio, use the **Terminal**
tab, not the **Console** tab. A prompt such as `>` followed by
`Error: unexpected symbol in "This individual"` indicates that documentation
was interpreted as R code; it is not an error produced by the Python tasks.

First open Terminal and enter the folder containing this README and all code
files. On the original author's computer, the command is:

```bash
cd '/Users/wangzai/Desktop/NTU/T2/6832-Reinforce Learning/At/submission'
```

If you downloaded the repository elsewhere, replace that path with the actual
downloaded folder. Continue with **Setup** below, then **Reproduce each task**.

## Files required to run

The assignment names four required deliverables: this README and the three
task code files. It does not prohibit supporting files. In this implementation,
upload all of these nine files together to GitHub:

```text
README.md
task1.py
task2.py
task3.py
market.py
plotting.py
environment.json
algorithm_settings.json
requirements.txt
```

Uploading only the first four files will not work, because the task files import
the shared code and read the configuration files. The complete submission package
also includes report sources, figures, recorded results and verification tools.
Cache folders such as `__pycache__`, `.mplconfig`, and `.cache` are not needed.

## Project

This individual assignment compares value iteration, policy iteration, and two
first-visit Monte Carlo control methods in the **same** finite investment MDP.
The final approved synthetic market is in `environment.json`. It uses 12
independent binomial stocks, six fixed-dollar portfolios, wealth states 50–149,
initial wealth 100, exit thresholds 50 and 150, CARA parameter 0.01, and weekly
discount factor 0.95. All reported final evaluations start at wealth 100.

## Setup

Use Python 3.12 (the version used for the recorded results). From this repository:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate` instead. NumPy and Matplotlib
are the only Python dependencies. No stock data, network downloads, or separate
input datasets are needed after dependency installation.

## Reproduce each task

Run these commands from the repository root:

```bash
python task1.py
python task2.py
python task3.py
```

Each task can run independently in the complete repository. Task 2 computes
its own value-iteration comparison, and Task 3 recomputes the policy-iteration
benchmark; neither depends on a previous task's saved output. Shared code is in
`market.py` and `plotting.py`, so include those files when downloading the code.

* **Task 1** starts from zero and performs synchronous Bellman sweeps until the
  maximum change across all wealth states is at most `1e-10`. It creates Figure 1,
  `figures/value_iteration.pdf` (also PNG), and `results/task1.json`, including the
  final value, greedy portfolio, and complete iteration trace.
* **Task 2** starts with P1 at every state, evaluates policies by a direct linear
  solve, and improves until unchanged. Within a numerical tie of `1e-12`, it
  retains the current action. It checks agreement with Task 1 within `1e-8`
  at every state. It creates Figure 2, `figures/policy_iteration.pdf` (also PNG),
  and Table 1 in `results/task2.json`, including initial, first-improved and final
  choices at wealth 60, 100 and 140.
* **Task 3** trains one exploring-starts policy and two fixed-epsilon on-policy
  policies (0.05 and 0.20), each from its own zero action-value table and an initial
  P1 greedy policy. Every feasible state-action pair has equal exploring-start
  probability. It uses the first occurrence of each **state-action pair** within
  an episode, includes the exit reward in discounted returns, updates sample
  means, then improves visited states only. Exact ties choose the lowest portfolio
  number. Every episode runs to exit, with no artificial horizon or truncation.
  It creates Figure 3, `figures/exploration_sensitivity.pdf` (also PNG), and
  `results/task3.json`, including all checkpoints, policies, action values,
  visit counts, and Table 2 from fresh test episodes.

Task 3 uses 200,000 episodes per run and checkpoints at 1,000, 5,000, 20,000,
50,000, 100,000 and 200,000 episodes. Checkpoint values are evaluated using the
known market law. Exploring starts is evaluated greedily; both epsilon-greedy
policies retain exploration. The benchmark is the converged Task 2 value.
Table 2 compares exploring starts and epsilon 0.05 on 10,000 **new** episodes
per policy, from the same initial wealth 100.

Return-generation seeds are 683201, 683202 and 683203; action/start RNG seeds
are respectively 783201, 783202 and 783203. Fresh-test return seeds are 1683201
and 1683202, and action seeds are 1783201 and 1783202. The code uses NumPy's
`default_rng` and samples all 12 independent stock returns each simulated week.
Repeated runs with the pinned environment reproduce stochastic results;
floating-point linear solves may differ slightly across platforms. Timings are
machine dependent. If threaded linear algebra is slow, set
`OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` before running Python.

## Model details and numerical safeguards

The smaller-move group is S1–S5 and S11; the larger-move group is S6–S10 and S12.
Within each group, index stocks by j = 0,...,5 in that order:

| Group | Up return | Down return | Up probability |
|---|---|---|---|
| Smaller moves | 0.16 + 0.02j | −(0.10 + 0.02j) | 0.41 + 0.02j |
| Larger moves | 0.32 + 0.04j | −(0.24 + 0.04j) | 0.42 + 0.02j |

| Portfolio | Total dollars | Equal-dollar allocation |
|---|---:|---|
| P1 | 40 | All 12 stocks |
| P2 | 80 | All 12 stocks |
| P3 | 80 | Smaller-move group |
| P4 | 80 | Larger-move group |
| P5 | 80 | S12 only |
| P6 | 40 | Smaller-move group |

Unused cash earns zero interest. A portfolio is feasible only when its total
cost does not exceed current wealth. A zero-investment action is not included.
Rewards use unprojected post-trade wealth; continuation wealth is rounded down
to the integer grid, and the remainder is discarded. Lower exit uses `Y < 50`;
upper exit uses `Y >= 150`. Both exits have zero continuation value, but their
last trade still earns utility. Rewards do not add cash.

The known law enumerates all 4,096 independent weekly up/down vectors. Gains are
computed first with rational arithmetic, then represented in exact 1/300-dollar
integer ticks. This avoids floating-point errors at grid and exit boundaries.
Terminal probability is kept separate from the nonterminal transition matrix.
The 100-state transition matrices need not sum to one: their missing mass is
exactly the lower- and upper-exit probabilities.

Final results include a configuration hash, settings and NumPy version. The
working folder may additionally contain `pilot_*`, `environment_comparison*`,
comparison scripts, and candidate files documenting exploratory design checks;
these are **not** final report data and are not required to run the submission.
Do not combine pilot results with figures generated from the final environment.

After all three tasks, verify numerical and fresh-test results:

```bash
python verify_results.py
```

This checks all-state VI/PI agreement, policy feasibility, checkpoint-policy
evaluation, 120 independent rational boundary/reward cases, and fresh-test
exit proportions and mean duration against exact absorption calculations.

## Report

`report.pdf` is the two-page report, with three figures and two tables.
`report.tex` is its source. The supplied template remains unchanged in
`MH6832_Report_Template.tex`. To regenerate the report using the confirmed
declaration (requires a LaTeX installation such as TeX Live or TinyTeX):

```bash
python build_report.py --remark 'None.'
pdflatex -interaction=nonstopmode -halt-on-error report.tex
pdflatex -interaction=nonstopmode -halt-on-error report.tex
```

The declaration is specific to this author's confirmed use of other students'
work; update it and the personal information if appropriate. `build_report.py`
without `--remark` creates an explicitly marked draft instead.

The repository URL and compiled report PDF must both be submitted on NTULearn.
Check the personal information and declaration before submission. Generating
these files does not publish a repository or submit the assignment.
