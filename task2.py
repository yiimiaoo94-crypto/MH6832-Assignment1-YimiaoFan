"""Task 2: exact-law policy iteration. Run: python3 task2.py."""
import time

import numpy as np

from market import build_model
from plotting import plt, save_figure, save_result, settings
from task1 import solve_value_iteration


def solve_policy_iteration(model, tie_tolerance=1e-12):
    policy = np.zeros(model['n'], dtype=int)
    history, trace = [], []
    while True:
        history.append(policy.copy())
        transition = model['transition'][np.arange(model['n']), policy]
        reward = model['mean_reward'][np.arange(model['n']), policy]
        value = np.linalg.solve(np.eye(model['n']) - model['gamma'] * transition, reward)
        evaluation_residual = float(np.max(abs(value - reward - model['gamma'] * (transition @ value))))
        trace.append(float(value[model['start']]))
        q = model['mean_reward'] + model['gamma'] * (model['transition'] @ value)
        q[~model['feasible']] = -np.inf
        improved = q.argmax(axis=1)
        keep = q.max(axis=1) - q[np.arange(model['n']), policy] <= tie_tolerance
        improved[keep] = policy[keep]
        if np.array_equal(policy, improved):
            return value, policy, history, trace, evaluation_residual, q
        policy = improved


def main():
    begin = time.perf_counter()
    model = build_model()
    config = settings()
    value, policy, history, trace, residual, q = solve_policy_iteration(
        model, config['task2']['improvement_tie_tolerance'])
    vi, vi_policy, _, _ = solve_value_iteration(model, config['task1']['stopping_max_absolute_change'])
    difference = float(np.max(abs(value - vi)))
    assert difference <= config['task2']['value_agreement_tolerance_with_task1_all_states']
    assert residual <= config['task2']['evaluation_residual_tolerance']
    differing = np.flatnonzero(policy != vi_policy)
    tie_differences = []
    for state in differing:
        gap = float(q[state].max() - q[state, vi_policy[state]])
        assert gap <= config['task2']['value_agreement_tolerance_with_task1_all_states']
        tie_differences.append(dict(wealth=int(model['grid'][state]),
                                    vi=f'P{vi_policy[state]+1}', pi=f'P{policy[state]+1}', gap=gap))
    rows = []
    for wealth in [60, 100, 140]:
        state = int(wealth - model['grid'][0])
        rows.append(dict(wealth=wealth, initial=f'P{history[0][state]+1}',
                         after_first_improvement=f'P{history[min(1,len(history)-1)][state]+1}',
                         final=f'P{policy[state]+1}'))
    result = dict(final_value_at_x0=float(value[model['start']]),
                  policy_evaluations=len(trace), policy_changes=len(trace)-1,
                  value_trace_at_x0=trace, values=value.tolist(),
                  greedy_policy=policy.tolist(), policy_history=[p.tolist() for p in history],
                  evaluation_residual=residual, bellman_residual=float(np.max(abs(q.max(axis=1)-value))),
                  max_value_difference_from_task1=difference, differing_choices=tie_differences,
                  table1=rows, seconds=time.perf_counter()-begin)
    save_result('task2', result, model)
    fig, ax = plt.subplots(figsize=(6.2, 1.45), layout='constrained')
    ax.plot(range(len(trace)), trace, 'o-', color='#26745a', linewidth=1.6, markersize=3)
    ax.set(xlabel='Policy round j (initial policy: j = 0)', ylabel=r'$v_{\pi_j}(x_0)$')
    ax.set_xticks(range(len(trace)))
    ax.grid(alpha=.2)
    save_figure(fig, 'policy_iteration')
    print({k: result[k] for k in ['final_value_at_x0','policy_evaluations','max_value_difference_from_task1','seconds']})


if __name__ == '__main__':
    main()
