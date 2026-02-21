# A2C Exploration on CartPole-v1

**Authors:** Madhi Mohamed Yassine et Mamadi Keita
**Course:** Reinforcement Learning - Université Dauphine Tunis

---

## Description

This project implements and analyzes 5 variants of the **Advantage Actor-Critic (A2C)** algorithm on the CartPole-v1 environment. Each agent explores a different aspect of A2C (bootstrapping, stochastic rewards, parallel workers, n-step returns).

## Agents Overview

| Agent | Description | K (workers) | n (steps) | Reward |
|-------|-------------|-------------|-----------|--------|
| 0 | Basic A2C (correct bootstrap) | 1 | 1 | Deterministic |
| 0b | Incorrect bootstrapping | 1 | 1 | Deterministic |
| 1 | Stochastic rewards (90% mask) | 1 | 1 | Stochastic |
| 2 | Multiple workers | 6 | 1 | Stochastic |
| 3 | n-step returns | 1 | 6 | Stochastic |
| 4 | Combined K×n | 6 | 6 | Stochastic |

## File Structure

```
projet_RL/
├── Projet.ipynb          # Main notebook (analysis + results)
├── config.py             # Hyperparameters configuration
├── utils.py              # Plotting and logging utilities
└── a2c_experiments/      # Saved training results (.pkl files)
```

## Key Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| Actor LR | 1e-5 | Learning rate for the policy network |
| Critic LR | 1e-3 | Learning rate for the value network |
| Gamma | 0.99 | Discount factor |
| Hidden size | 64 | Neurons per hidden layer |
| Activation | Tanh | Activation function |
| Max steps | 500 000 | Training budget per agent |
| Seeds | 123, 345, 456 | For reproducibility |

## How to Reproduce Results

### Option 1 : Load Pre-trained Results (~2 minutes)

1. Install dependencies:
```bash
pip install gymnasium torch matplotlib seaborn numpy tqdm
```

2. Open `Projet.ipynb` and run the setup cells (imports, class definitions)
3. Run the **"LOAD ALL SAVED RESULTS"** cell to load pre-trained metrics from `a2c_experiments/`
4. Run the remaining cells to generate all plots and analysis

### Option 2 : Train From Scratch (~6 hours)

**Training time estimates (per seed):**
- Agent 0 (K=1, n=1): ~37 min × 3 seeds = 111 min
- Agent 0b (incorrect bootstrap): ~25 min × 3 seeds = 75 min
- Agent 1 (stochastic, K=1, n=1): ~27 min × 3 seeds = 81 min
- Agent 2 (K=6, n=1): ~13 min × 3 seeds = 39 min
- Agent 3 (K=1, n=6): ~8 min × 3 seeds = 24 min
- Agent 4 (K=6, n=6): ~6 min × 3 seeds = 18 min
- **Total: ~6 hours**

Run each agent's training cells sequentially for seeds 123, 345, 456. Results save automatically to `a2c_experiments/`.
