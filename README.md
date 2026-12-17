# Policy Manifolds

Interpretable reinforcement learning with minimal Kolmogorov-Arnold Network (KAN) policies.

KAN policies replace standard MLP layers with learnable B-spline activations on each edge. The result: controllers with 22 to 3,531 parameters that solve standard benchmarks, versus the 5,000 to 160,000 parameters typical of MLP policies.

**Live demo**: [policymanifolds.com](https://policymanifolds.com)

## Results

| Environment | Architecture | Grid | KAN Params | Score | Target |
|---|---|---:|---:|---:|---:|
| InvertedPendulum-v5 | 4 → 1 | 1 | 22 | 1,000 | 950 |
| Pendulum-v1 | 3 → 1 → 1 | 2 | 26 | -185 | -200 |
| InvertedDblPendulum-v5 | 9 → 1 | 1 | 47 | 9,360 | 9,100 |
| HalfCheetah-v5 | 17 → 1 | 1 | 97 | 4,426 | 4,800 |
| Reacher-v5 | 10 → 2 | 1 | 106 | -5.7 | -3.75 |
| CartPole-v1 | 4 → 2 → 2 | 5 | 114 | 500 | 500 |
| Acrobot-v1 | 6 → 2 | 5 | 117 | -84 | -100 |
| Hopper-v5 | 11 → 2 | 2 | 141 | 3,428 | 3,800 |
| Swimmer-v5 | 8 → 2 | 5 | 150 | 116 | 360 |
| Walker2d-v5 | 17 → 2 | 5 | 324 | 4,205 | 4,000 |
| LunarLander-v3 | 8 → 8 → 8 | 5 | 1,188 | 269 | 200 |
| Ant-v5 | 105 → 2 | 2 | 1,284 | 2,959 | 6,000 |
| MountainCar-v0 | 2 → 16 → 16 | 5 | 2,643 | -101 | -110 |
| Humanoid-v5 | 348 → 2 | 1 | 3,531 | 5,534 | 6,000 |

Scores are from deployed demo checkpoints. A linear action head follows the KAN layers (not counted in the architecture column but included in parameter counts). Classic Control scores without embedded metadata are from the original training evaluation.

## Download trained policies

In the [live demo](https://policymanifolds.com), select an environment and click
**Download model weights** beneath the training algorithm. Each download contains
the original checkpoint, portable weights, required normalization, and a runnable
inference example. See [website instructions](website/README.md) for local use and
inference reproduction.

## Quick Start

```bash
pip install inkan stable-baselines3 gymnasium
python train/train_kan_ppo.py
```

This trains a 114-parameter KAN policy on CartPole and saves the model. The policy achieves a perfect 500/500 score.

## Train Any Environment

Each config in `configs/` specifies the architecture, grid size, and hyperparameters used to produce the results above.

```bash
# CartPole (PPO, 100K steps, ~1 min)
python train/train_kan_ppo.py

# Pendulum (SAC, 200K steps, ~5 min)
python train/train_pendulum.py

# Acrobot (PPO, 500K steps, ~10 min)
python train/train_acrobot.py

# MountainCar (PPO, 1M steps, ~20 min)
python train/train_mountaincar.py
```

MuJoCo environments use SAC with an MLP critic (discarded after training):

```bash
pip install gymnasium[mujoco]
# See configs/ for architecture and hyperparameters
```

## How It Works

A standard MLP policy has fixed activations (ReLU, Tanh) shared across all neurons. A KAN policy places a learnable B-spline activation on each edge:

```
MLP:  y = ReLU(W @ x + b)           # fixed activation, learned weights
KAN:  y = sum_i spline_i(x_i)       # learned activation per edge
```

Each spline has `grid_size + 3` cubic B-spline coefficients plus a residual weight. A KAN layer with 4 inputs and 2 outputs has 12 edges, each learning its own nonlinear function. The entire policy is small enough to visualize and interpret.

## Repository Structure

```
configs/          Environment configs (architecture, hyperparameters, results)
train/            Training scripts
models/           Saved model checkpoints
website/          Interactive web demo (policymanifolds.com)
deployment/       Terraform infrastructure
```

## Requirements

```
inkan==0.5.2
stable-baselines3>=2.7
gymnasium>=1.1
torch>=2.8
```

## Citation

If you use this work, please cite:

```bibtex
@software{policymanifolds2026,
  author = {Mysore, Naveen},
  title = {Policy Manifolds: Interpretable RL with Minimal KAN Policies},
  url = {https://policymanifolds.com},
  year = {2026}
}
```

## Related Work

- [InKAN](https://pypi.org/project/inkan/) - B-spline KAN implementation used in this project
- [Exact Spline Merging](https://arxiv.org/abs/2609.16579) - Distributed aggregation of spline models

## Author

[Naveen Mysore](https://naveenmn.github.io/) - University of California, Santa Barbara
