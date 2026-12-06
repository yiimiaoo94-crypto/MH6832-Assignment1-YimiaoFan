"""Task 1: synchronous value iteration. Run: python3 task1.py."""
import time

import numpy as np

from market import ROOT, build_model
from plotting import plt, save_figure, save_result, settings


def solve_value_iteration(model, tolerance):
    value = np.zeros(model['n'])
    trace = [0.]
    while True:
        q = model['mean_reward'] + model['gamma'] * (model['transition'] @ value)
        q[~model['feasible']] = -np.inf
        updated = q.max(axis=1)
        change = float(np.max(abs(updated - value)))
        value = updated
        trace.append(float(value[model['start']]))
        if change <= tolerance:
            break
    q = model['mean_reward'] + model['gamma'] * (model['transition'] @ value)
    q[~model['feasible']] = -np.inf
    greedy = q.argmax(axis=1)
    return value, greedy, trace, change


def main():
    begin = time.perf_counter()
    model = build_model()
    tolerance = settings()['task1']['stopping_max_absolute_change']
    value, greedy, trace, change = solve_value_iteration(model, tolerance)
    result = dict(tolerance=tolerance, sweeps=len(trace) - 1,
                  final_max_change=change, final_value_at_x0=trace[-1],
                  greedy_at_x0=f'P{greedy[model["start"]] + 1}',
                  values=value.tolist(), greedy_policy=greedy.tolist(),
                  value_trace_at_x0=trace, seconds=time.perf_counter() - begin)
    save_result('task1', result, model)
    fig, ax = plt.subplots(figsize=(6.2, 1.45), layout='constrained')
    ax.plot(range(len(trace)), trace, color='#174778', linewidth=1.6)
    ax.set(xlabel='Sweep k', ylabel=r'$v_k(x_0)$')
    ax.grid(alpha=.2)
    save_figure(fig, 'value_iteration')
    print({k: result[k] for k in ['sweeps', 'final_value_at_x0', 'greedy_at_x0', 'seconds']})


if __name__ == '__main__':
    main()
