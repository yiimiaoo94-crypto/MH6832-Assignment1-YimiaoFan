"""Task 3: both first-visit Monte Carlo control methods.

Run: python3 task3.py
All episodes run to actual exit. Checkpoint values use the exact market law.
"""
import time

import numpy as np

from market import build_model, evaluate, policy_matrix, sample_policy, train
from plotting import plt, save_figure, save_result, settings
from task2 import solve_policy_iteration


def main():
    begin = time.perf_counter()
    model = build_model()
    config = settings()['task3']
    value, _, _, _, _, _ = solve_policy_iteration(model)
    optimum = float(value[model['start']])
    runs = []
    choices = [(None, config['exploring_starts']['return_sampling_seed'])]
    choices += [(r['epsilon'], r['return_sampling_seed']) for r in config['epsilon_greedy_runs']]
    for epsilon, seed in choices:
        # Action/start RNG seed is return seed + 100000, as recorded in settings.
        run = train(model, epsilon, seed, config['checkpoints'], optimum, test_episodes=0)
        runs.append(run)
        save_result('task3', dict(complete=False, benchmark_value=optimum, runs=runs), model)
    test = config['final_test']
    table2 = []
    for i, run in enumerate(runs[:2]):
        greedy = np.array(run['final_greedy_policy'])
        epsilon = run['epsilon'] or 0
        measurements = sample_policy(model, greedy, epsilon, test['fresh_episodes_per_policy'],
                                     test['return_sampling_seeds'][i])
        table2.append(dict(policy='Exploring starts' if i == 0 else 'epsilon = 0.05',
                           epsilon=epsilon, **measurements))
    result = dict(complete=True, benchmark_value=optimum, runs=runs, table2=table2,
                  seconds=time.perf_counter()-begin)
    save_result('task3', result, model)
    fig, ax = plt.subplots(figsize=(6.2, 1.65), layout='constrained')
    for run, color, label in zip(runs, ['#174778','#26745a','#bd6131'],
                                  ['Exploring starts', r'$\varepsilon=0.05$', r'$\varepsilon=0.20$']):
        points = run['checkpoints']
        ax.plot([p['episodes'] for p in points], [p['gap'] for p in points],
                'o-', markersize=3, linewidth=1.5, color=color, label=label)
    ax.set(xlabel='Training episodes n (log scale)', ylabel=r'$v^*(x_0)-v_{\pi_n}(x_0)$', xscale='log')
    ax.grid(alpha=.2)
    ax.legend(frameon=False, fontsize=7)
    save_figure(fig, 'exploration_sensitivity')
    print('Total seconds:', result['seconds'])
    print('Table 2:', table2)


if __name__ == '__main__':
    main()
