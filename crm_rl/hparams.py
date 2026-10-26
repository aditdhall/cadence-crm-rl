"""Hyperparameter settings tried for each algorithm.

Small, fixed grids with the same number of settings and the same training
budget for DQN and PPO. Settings are chosen on validation customers only.
"""
TIMESTEPS = 1_000_000

_PPO_BASE = dict(n_envs=8, n_steps=256, batch_size=256, n_epochs=10, gamma=0.99,
                 gae_lambda=0.95, policy_kwargs=dict(net_arch=[64, 64]))
_DQN_BASE = dict(buffer_size=100_000, learning_starts=5_000, batch_size=64, gamma=0.99,
                 train_freq=4, target_update_interval=2_000, exploration_final_eps=0.02,
                 policy_kwargs=dict(net_arch=[64, 64]))

GRID = {
    "ppo": {
        "lr3e-4_ent0":    {**_PPO_BASE, "learning_rate": 3e-4, "ent_coef": 0.0},
        "lr3e-4_ent0.01": {**_PPO_BASE, "learning_rate": 3e-4, "ent_coef": 0.01},
        "lr1e-4_ent0":    {**_PPO_BASE, "learning_rate": 1e-4, "ent_coef": 0.0},
        "lr1e-4_ent0.01": {**_PPO_BASE, "learning_rate": 1e-4, "ent_coef": 0.01},
        "lr3e-4_ent0_rollout1024": {**_PPO_BASE, "learning_rate": 3e-4, "ent_coef": 0.0,
                                    "n_steps": 1024, "batch_size": 512},
        "lr3e-4_ent0.01_rollout1024": {**_PPO_BASE, "learning_rate": 3e-4, "ent_coef": 0.01,
                                       "n_steps": 1024, "batch_size": 512},
    },
    "dqn": {
        "lr1e-4_explore0.1": {**_DQN_BASE, "learning_rate": 1e-4, "exploration_fraction": 0.1},
        "lr1e-4_explore0.3": {**_DQN_BASE, "learning_rate": 1e-4, "exploration_fraction": 0.3},
        "lr5e-4_explore0.1": {**_DQN_BASE, "learning_rate": 5e-4, "exploration_fraction": 0.1},
        "lr5e-4_explore0.3": {**_DQN_BASE, "learning_rate": 5e-4, "exploration_fraction": 0.3},
        "lr1e-4_explore0.1_gamma0.999": {**_DQN_BASE, "learning_rate": 1e-4,
                                         "exploration_fraction": 0.1, "gamma": 0.999},
        "lr1e-4_explore0.3_gamma0.999": {**_DQN_BASE, "learning_rate": 1e-4,
                                         "exploration_fraction": 0.3, "gamma": 0.999},
    },
}

TUNING_SEEDS = (100, 101)          # used only to pick a setting
FINAL_SEEDS = (0, 1, 2, 3, 4)      # fresh seeds for the reported results
