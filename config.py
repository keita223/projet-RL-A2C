import torch.nn as nn

class Config:
    """Hyperparametres centralises pour l'entrainement A2C sur CartPole-v1."""

    # Environnement
    env_name = "CartPole-v1"

    # Architecture : 2 couches cachees de 64 neurones avec Tanh
    # Tanh est prefere a ReLU en RL pour stabiliser les gradients
    hidden_size = 64
    activation = nn.Tanh

    # Learning rates : acteur petit (politique change lentement),
    # critique grand (doit apprendre vite pour guider l'acteur)
    actor_lr = 1e-5
    critic_lr = 1e-3

    # Discount : 0.99 = l'agent valorise le futur sans exploser les retours
    gamma = 0.99

    # Entrainement
    max_steps = 500_000
    eval_interval = 20_000   # Evaluation avec politique gloutonne tous les 20k pas
    log_interval = 1_000
    num_eval_episodes = 10   # Moyenne sur 10 episodes pour une mesure fiable

    # Parametres specifiques par agent (surcharges a la creation)
    K = 1  # Nombre de workers paralleles (K=6 pour Agents 2 et 4)
    n = 1  # n-step returns (n=6 pour Agents 3 et 4)

    # 3 seeds pour verifier la reproductibilite des resultats
    seeds = [123, 345, 456]

    # Masquage de recompense : 0.9 = 90% des recompenses sont mises a 0 (Agent 1)
    mask_reward_prob = 0.0

    save_dir = "a2c_experiments"
