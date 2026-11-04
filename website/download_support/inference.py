"""Portable deterministic inference for the actor shipped in this download.

Only NumPy is needed for policy.predict(). The CLI also needs Gymnasium and the
selected environment's simulator dependencies. No checkpoint unpickling occurs.
"""
import argparse
import json
from pathlib import Path
import numpy as np


class Policy:
    def __init__(self, actor_path=None):
        path = Path(actor_path) if actor_path else Path(__file__).with_name('actor.json')
        raw = json.loads(path.read_text())
        self.environment = raw.get('environment', 'CartPole-v1')
        self.pendulum = raw['format'] == 'inkan-pendulum-actor-v1'
        self.continuous = self.pendulum or raw.get('action_mapping') == 'tanh_then_box_rescale'
        self.layers = raw['layers']
        inputs = len(self.layers[0]['coefficients'][0])
        self.scale = np.asarray(raw.get('observation_scale', raw.get('observationScale')) or [1.] * inputs, dtype=np.float32)
        self.normalization = raw.get('observation_normalization', raw.get('observationNormalization'))
        self.head = raw['mean_head'] if self.pendulum else raw['head']
        self.low = np.asarray([-raw['torque_limit']] if self.pendulum else raw.get('action_low', []))
        self.high = np.asarray([raw['torque_limit']] if self.pendulum else raw.get('action_high', []))

    def predict(self, observations):
        dtype = np.float64 if self.continuous and not self.pendulum else np.float32
        x = np.asarray(observations, dtype=dtype)
        single = x.ndim == 1
        x = np.atleast_2d(x)
        if x.shape[-1] != len(self.scale):
            raise ValueError(f'Expected {len(self.scale)} observation features.')
        if self.normalization:
            n = self.normalization
            x = np.clip((x - np.asarray(n['mean'])) / np.sqrt(np.asarray(n['var']) + n['epsilon']), -n['clip'], n['clip']).astype(np.float32)
        x = (x.astype(np.float32) / self.scale).astype(np.float64)
        for layer in self.layers:
            coefficients = np.asarray(layer['coefficients'])
            base = np.asarray(layer.get('base_weights', layer.get('baseWeights')))
            start = layer.get('grid_start', layer.get('gridStart'))
            inv_h = layer.get('inv_h', layer.get('invH'))
            u = (x[:, :, None] - start) * inv_h - np.arange(coefficients.shape[-1])
            s = np.maximum(0, np.minimum(u, 4-u)); v = np.maximum(0, s-1)
            basis = np.where(s <= 1, s**3, 1 + v*(3 + v*(3-3*v))) / 6
            residual = x / (1 + np.exp(np.clip(-x, -700, 700)))
            x = np.einsum('bik,oik->bo', basis, coefficients) + np.einsum('bi,oi->bo', residual, base)
        logits = np.einsum('bi,oi->bo', x, np.asarray(self.head['weight'])) + np.asarray(self.head['bias'])
        actions = self.low + (np.tanh(logits)+1)*.5*(self.high-self.low) if self.continuous else np.argmax(logits, axis=-1)
        return actions[0] if single else actions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--actor', type=Path, default=Path(__file__).with_name('actor.json'))
    parser.add_argument('--episodes', type=int, default=10)
    parser.add_argument('--seed', type=int, default=100000)
    parser.add_argument('--output', type=Path, help='Optional evaluation JSON file')
    args = parser.parse_args()
    if args.episodes < 1 or not 0 <= args.seed <= 4294967295:
        parser.error('Use positive episodes and an unsigned 32-bit seed.')
    import gymnasium as gym
    policy = Policy(args.actor)
    env = gym.make(policy.environment)
    episodes = []
    try:
        for seed in range(args.seed, args.seed + args.episodes):
            observation, _ = env.reset(seed=seed); total = 0.; steps = 0
            while True:
                observation, reward, terminated, truncated, _ = env.step(policy.predict(observation))
                total += float(reward); steps += 1
                if terminated or truncated:
                    break
            episodes.append({'seed': seed, 'return': total, 'steps': steps})
    finally:
        env.close()
    returns = [e['return'] for e in episodes]
    result = {'environment': policy.environment, 'mean_return': float(np.mean(returns)),
              'std_return': float(np.std(returns)), 'episodes': episodes}
    text = json.dumps(result, indent=2) + '\n'
    if args.output:
        args.output.write_text(text)
    print(text, end='')


if __name__ == '__main__':
    main()
