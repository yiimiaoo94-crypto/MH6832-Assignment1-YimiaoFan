"""Shared finite-market model and complete-episode Monte Carlo implementation.

All monetary transitions use exact integer ticks (1/300 dollar) for this
approved environment, preventing floating-point grid-boundary errors.
"""
import json
import platform
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def build_model(config=None):
    c = config if config is not None else json.loads((ROOT / 'environment.json').read_text())
    stocks = c['market']['stocks']
    w = c['wealth']
    grid = np.arange(w['lower_bound'], w['upper_bound'], w['grid_step'])
    if w['grid_step'] != 1:
        raise ValueError('This implementation uses the approved one-dollar grid')
    bits = ((np.arange(2 ** len(stocks))[:, None] >> np.arange(len(stocks))) & 1).astype(bool)
    p = np.array([s['up_probability'] for s in stocks])
    probability = np.prod(np.where(bits, p, 1 - p), axis=1)
    # Exact rational gains avoid rounding an integer-boundary outcome downward.
    gains = []
    scale = 300
    for a in c['portfolios']:
        amounts = [Fraction(a['total_investment'], len(a['stocks'])) if s['id'] in a['stocks'] else Fraction(0) for s in stocks]
        lo = sum(amount * Fraction(str(s['down_return'])) for amount, s in zip(amounts, stocks))
        increments = [amount * (Fraction(str(s['up_return'])) - Fraction(str(s['down_return']))) for amount, s in zip(amounts, stocks)]
        assert (lo * scale).denominator == 1
        assert all((z * scale).denominator == 1 for z in increments)
        gains.append(int(lo * scale) + bits @ np.array([int(z * scale) for z in increments]))
    gains = np.array(gains)
    feasible = np.array([[a['total_investment'] <= x for a in c['portfolios']] for x in grid])
    next_state = (grid[:, None, None] * scale + gains[None, :, :] - grid[0] * scale) // scale
    y = grid[:, None, None] + gains[None, :, :] / scale
    reward = -np.expm1(-c['utility']['alpha'] * y)
    n, actions = feasible.shape
    transition = np.zeros((n, actions, n))
    low = np.zeros((n, actions))
    high = np.zeros((n, actions))
    for x in range(n):
        for a in range(actions):
            target = next_state[x, a]
            inside = (target >= 0) & (target < n)
            transition[x, a] = np.bincount(target[inside], weights=probability[inside], minlength=n)
            low[x, a] = probability[target < 0].sum()
            high[x, a] = probability[target >= n].sum()
    mean_reward = reward @ probability
    assert np.allclose(transition.sum(axis=2) + low + high, 1, atol=1e-12)
    assert abs(probability.sum() - 1) < 1e-12
    return dict(c=c, p=p, grid=grid, feasible=feasible, next_state=next_state,
                reward=reward, transition=transition, low=low, high=high,
                mean_reward=mean_reward, gamma=c['utility']['discount_factor'],
                start=int(w['initial'] - grid[0]), n=n, actions=actions)


def policy_matrix(m, greedy, epsilon=0):
    pi = epsilon * m['feasible'] / m['feasible'].sum(axis=1)[:, None]
    pi[np.arange(m['n']), greedy] += 1 - epsilon
    return pi


def evaluate(m, pi, exits=False):
    transition = np.einsum('sa,sak->sk', pi, m['transition'])
    reward = np.sum(pi * m['mean_reward'], axis=1)
    value = np.linalg.solve(np.eye(m['n']) - m['gamma'] * transition, reward)
    result = {'value': float(value[m['start']])}
    if exits:
        rhs = np.column_stack((np.sum(pi * m['low'], axis=1), np.sum(pi * m['high'], axis=1), np.ones(m['n'])))
        outcome = np.linalg.solve(np.eye(m['n']) - transition, rhs)[m['start']]
        result.update(lower_exit=float(outcome[0]), upper_exit=float(outcome[1]), mean_weeks=float(outcome[2]))
    return result


def benchmark(m):
    greedy = np.zeros(m['n'], dtype=int)
    rounds = 0
    while True:
        rounds += 1
        P = m['transition'][np.arange(m['n']), greedy]
        r = m['mean_reward'][np.arange(m['n']), greedy]
        value = np.linalg.solve(np.eye(m['n']) - m['gamma'] * P, r)
        q = m['mean_reward'] + m['gamma'] * (m['transition'] @ value)
        q[~m['feasible']] = -np.inf
        new = q.argmax(axis=1)
        keep = q.max(axis=1) - q[np.arange(m['n']), greedy] <= 1e-12
        new[keep] = greedy[keep]
        if np.array_equal(new, greedy):
            return float(value[m['start']]), greedy, rounds, float(np.max(abs(q.max(axis=1) - value)))
        greedy = new


class Outcomes:
    """Sample all 12 independent Bernoulli returns, using a buffered stream."""
    def __init__(self, seed, p):
        self.rng = np.random.default_rng(seed)
        self.p = p
        self.buffer = np.array([], dtype=np.int64)
        self.index = 0

    def draw(self):
        if self.index == len(self.buffer):
            bits = self.rng.random((65536, len(self.p))) < self.p
            self.buffer = bits @ (1 << np.arange(len(self.p)))
            self.index = 0
        out = self.buffer[self.index]
        self.index += 1
        return out


def sample_policy(m, greedy, epsilon, episodes, seed):
    stream = Outcomes(seed, m['p'])
    rng = np.random.default_rng(seed + 100000)
    available = [np.flatnonzero(row) for row in m['feasible']]
    lengths, lows = [], 0
    begin = time.perf_counter()
    for _ in range(episodes):
        x = m['start']
        weeks = 0
        while 0 <= x < m['n']:
            a = greedy[x]
            if epsilon and rng.random() < epsilon:
                a = int(rng.choice(available[x]))
            x = int(m['next_state'][x, a, stream.draw()])
            weeks += 1
        lengths.append(weeks)
        lows += x < 0
    seconds = time.perf_counter() - begin
    return dict(episodes=episodes, seed=seed, mean_weeks=float(np.mean(lengths)),
                median_weeks=float(np.median(lengths)), p95_weeks=float(np.quantile(lengths, .95)),
                p99_weeks=float(np.quantile(lengths, .99)), max_weeks=int(max(lengths)),
                lower_exit=lows / episodes, upper_exit=1 - lows / episodes,
                seconds=seconds, total_weeks=int(sum(lengths)))


def train(m, epsilon, seed, checkpoints, optimum, test_episodes=3000):
    stream = Outcomes(seed, m['p'])
    rng = np.random.default_rng(seed + 100000)
    available = [np.flatnonzero(row) for row in m['feasible']]
    pairs = np.argwhere(m['feasible'])
    q = np.zeros(m['feasible'].shape)
    counts = np.zeros(q.shape, dtype=np.int64)
    greedy = np.zeros(m['n'], dtype=int)
    lengths, records, low = [], [], 0
    begin = time.perf_counter()
    evaluation_seconds = 0
    for episode in range(1, max(checkpoints) + 1):
        if epsilon is None:
            x, a = map(int, pairs[rng.integers(len(pairs))])
        else:
            x = m['start']
            a = int(rng.choice(available[x])) if rng.random() < epsilon else int(greedy[x])
        path = []
        while True:
            outcome = stream.draw()
            path.append((x, a, float(m['reward'][x, a, outcome])))
            x = int(m['next_state'][x, a, outcome])
            if x < 0 or x >= m['n']:
                break
            a = int(greedy[x])
            if epsilon is not None and rng.random() < epsilon:
                a = int(rng.choice(available[x]))
        # Discount through the entire episode, including the exit trade.
        returns = [0.] * len(path)
        g = 0.
        for t in range(len(path) - 1, -1, -1):
            g = path[t][2] + m['gamma'] * g
            returns[t] = g
        seen, visited = set(), set()
        for t, (state, action, _) in enumerate(path):
            visited.add(state)
            if (state, action) not in seen:
                seen.add((state, action))
                counts[state, action] += 1
                q[state, action] += (returns[t] - q[state, action]) / counts[state, action]
        for state in visited:
            choices = available[state]
            greedy[state] = choices[np.argmax(q[state, choices])]
        lengths.append(len(path))
        low += x < 0
        if episode in checkpoints:
            ev_start = time.perf_counter()
            metrics = evaluate(m, policy_matrix(m, greedy, epsilon or 0))
            evaluation_seconds += time.perf_counter() - ev_start
            records.append(dict(episodes=episode, gap=optimum - metrics['value'],
                                greedy_at_x0=f'P{greedy[m["start"]] + 1}',
                                elapsed_seconds=time.perf_counter() - begin,
                                **metrics))
            print('Checkpoint', epsilon, seed, records[-1], flush=True)
    seconds = time.perf_counter() - begin
    return dict(epsilon=epsilon, seed=seed, initial_policy='P1 at every state',
                q_initial=0, tie_rule='lowest portfolio number among exact maxima',
                exploring_start_distribution='uniform over all 480 feasible pairs' if epsilon is None else None,
                checkpoints=records, seconds=seconds, evaluation_seconds=evaluation_seconds,
                mean_training_weeks=float(np.mean(lengths)), p99_training_weeks=float(np.quantile(lengths, .99)),
                max_training_weeks=int(max(lengths)), total_weeks=int(sum(lengths)),
                feasible_pairs_visited=int(np.count_nonzero(counts)),
                final_greedy_policy=[int(a) for a in greedy],
                final_action_values=q.tolist(), final_visit_counts=counts.tolist(),
                final_exact=evaluate(m, policy_matrix(m, greedy, epsilon or 0), exits=True),
                final_fresh_test=sample_policy(m, greedy, epsilon or 0, test_episodes, seed + 50000)
                if test_episodes else None)

