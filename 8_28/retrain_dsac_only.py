# -*- coding: utf-8 -*-
"""
只重跑 DSAC 一个算法（用来验证 target_entropy_ratio / batch_size 修复是否有效）

用法:
  确保 dqn_ablation_and_multiseed.py 和 alibaba_gpu_trace.csv
  都在同一目录下，然后:

      python retrain_dsac_only.py

  跑完直接打印出新的 DSAC 那一行结果，格式和 Table 11 对齐，
  可以直接复制替换论文里 DSAC 那一行。

  如果效果不理想，改下面 TARGET_ENTROPY_RATIO 的值再跑一次即可，
  不用改 dqn_ablation_and_multiseed.py 里的默认值。
"""

import numpy as np
import random
import torch

from dqn_ablation_and_multiseed3 import (
    ExperimentConfig, TaskSchedulingEnv, SACAgent,
    train_rl_agent, evaluate_algorithm
)

# ============ 可以在这里直接改，不用动主文件 ============
TARGET_ENTROPY_RATIO = 0.4   # 原来是 0.98，问题严重的话可以再往下试 0.2 / 0.3
BATCH_SIZE = 256
SEED = 42
EVAL_EPISODES = 20
# ========================================================

if __name__ == '__main__':
    np.random.seed(SEED)
    random.seed(SEED)
    torch.manual_seed(SEED)

    # 和 Table 11（Alibaba trace 实验）保持完全一致的环境设置
    config = ExperimentConfig(
        num_boards=7, num_servers=1, wireless_ratio=1.0,
        episodes=2000, max_steps=1000, time_step=5.0,
        task_arrival_rate=(0, 1.5),
        save_path="saved_models/dsac_retrain_v2",   # ✅ 新路径，不会误加载旧的坏模型
    )

    env = TaskSchedulingEnv(config=config)
    device_names = [d.name for d in env.devices]
    env.use_action_mask = False  # DSAC 和其他 baseline 一样不用掩码

    print(f"\n🔥 重新训练 DSAC (target_entropy_ratio={TARGET_ENTROPY_RATIO}, batch_size={BATCH_SIZE}) ...")
    agent = SACAgent(
        env.state_dim, env.action_dim, device_names,
        batch_size=BATCH_SIZE,
        target_entropy_ratio=TARGET_ENTROPY_RATIO,
    )

    train_rl_agent(agent, env, config, f"DSAC_retrain_ratio{TARGET_ENTROPY_RATIO}")
    agent.save(f"{config.save_path}_final.pt")

    # 固定评估种子，方便和 Table 11 里其他算法的评估口径保持一致
    np.random.seed(SEED + 10000)
    random.seed(SEED + 10000)
    torch.manual_seed(SEED + 10000)

    print("\n📈 评估中...")
    res = evaluate_algorithm(agent, env, episodes=EVAL_EPISODES, algorithm_type='rl')

    reward_mean, reward_std = np.mean(res['episode_rewards']), np.std(res['episode_rewards'])
    latency_mean, latency_std = np.mean(res['avg_wait_times']), np.std(res['avg_wait_times'])
    energy_mean, energy_std = np.mean(res['total_energy']) / 1000.0, np.std(res['total_energy']) / 1000.0
    vio_mean, vio_std = np.mean(res['sla_violation_rate']), np.std(res['sla_violation_rate'])

    print("\n" + "=" * 100)
    print(f"新 DSAC 结果 (target_entropy_ratio={TARGET_ENTROPY_RATIO}, batch_size={BATCH_SIZE})")
    print("=" * 100)
    print(f"{'Algorithm':<20}{'Avg Reward':>22}{'Latency (s)':>18}{'Energy (kJ)':>18}{'SLA Violation (%)':>20}")
    print("-" * 100)
    print(f"{'Discrete SAC (DSAC)':<20}"
          f"{f'{reward_mean:.1f} ± {reward_std:.1f}':>22}"
          f"{f'{latency_mean:.2f} ± {latency_std:.2f}':>18}"
          f"{f'{energy_mean:.1f} ± {energy_std:.1f}':>18}"
          f"{f'{vio_mean:.1f} ± {vio_std:.1f}':>20}")
    print("=" * 100)
    print("\n直接对照旧的 DSAC 行(93.1 ± 1.1 违规率)，看新结果有没有明显改善。")
