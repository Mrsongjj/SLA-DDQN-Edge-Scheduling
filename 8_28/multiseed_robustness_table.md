### Multi-seed robustness validation (mean ± std across independent training seeds)

| Algorithm | Metric | Per-seed values | Mean ± Std |
|---|---|---|---|
| SLA-DDQN (Ours) | episode_rewards | [-13732.38, -11120.70, -11970.14] | -12274.41 ± 1087.71 |
| SLA-DDQN (Ours) | sla_violation_rate | [40.88, 38.82, 41.03] | 40.24 ± 1.01 |
| SLA-DDQN (Ours) | avg_wait_times | [88.21, 76.44, 87.29] | 83.98 ± 5.35 |
| SLA-DDQN (Ours) | total_energy | [1396991.92, 1389756.72, 1392536.80] | 1393095.15 ± 2980.02 |
| PPO-Lagrangian (CRL) | episode_rewards | [-139124.52, -69813.49, -53236.58] | -87391.53 ± 37201.48 |
| PPO-Lagrangian (CRL) | sla_violation_rate | [53.77, 52.03, 49.73] | 51.84 ± 1.66 |
| PPO-Lagrangian (CRL) | avg_wait_times | [205.97, 150.45, 140.87] | 165.77 ± 28.70 |
| PPO-Lagrangian (CRL) | total_energy | [1327599.16, 1407877.10, 1372216.77] | 1369231.01 ± 32841.26 |
| Penalty-based Constrained DQN | episode_rewards | [-210879.06, -75545.01, -29373.62] | -105265.90 ± 77021.88 |
| Penalty-based Constrained DQN | sla_violation_rate | [68.43, 55.84, 49.07] | 57.78 ± 8.02 |
| Penalty-based Constrained DQN | avg_wait_times | [238.84, 140.52, 102.72] | 160.69 ± 57.37 |
| Penalty-based Constrained DQN | total_energy | [1598246.30, 1396721.24, 1391738.83] | 1462235.46 ± 96195.70 |