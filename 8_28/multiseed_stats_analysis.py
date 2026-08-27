# -*- coding: utf-8 -*-
"""
从 run_multiseed_validation() 保存的 multiseed_all_algorithms_results.pkl 里，
针对 5 个独立训练种子的 seed-level 均值，计算：
  1. 95% 置信区间 (t分布, df=4)
  2. SLA-DDQN vs 每个基线的配对检验 (paired t-test)
     配对的依据: 同一个 seed 下，所有算法面对的是同一套任务流/评估种子，
     天然构成配对样本，比无配对的检验更有效地控制"seed本身难度差异"这个
     混淆变量。

⚠️ n=5 相比大样本依然偏小，配对t检验在这个样本量下功效有限，
   报告时应同时给出效应量(Cohen's d for paired samples)，
   并如实说明样本量对检验功效的限制，不宜过度解读 p 值。

用法:
    python multiseed_stats_analysis.py
"""

import pickle
import numpy as np
from scipy import stats


def load_results(path='multiseed_all_algorithms_results.pkl'):
    with open(path, 'rb') as f:
        return pickle.load(f)


def paired_cohens_d(x, y):
    """配对样本的 Cohen's d：差值均值 / 差值标准差"""
    diff = np.asarray(x) - np.asarray(y)
    if np.std(diff, ddof=1) == 0:
        return 0.0
    return float(np.mean(diff) / np.std(diff, ddof=1))


def analyze(metric='sla_violation_rate', target_algo='SLA-DDQN (Ours)',
            data=None):
    seed_level = data['seed_level_results']
    seeds = data['seeds']
    n = len(seeds)

    target_vals = np.asarray(seed_level[target_algo][metric], dtype=float)
    target_mean = np.mean(target_vals)
    target_std = np.std(target_vals, ddof=1)
    sem = stats.sem(target_vals)
    ci_lo, ci_hi = stats.t.interval(0.95, n - 1, loc=target_mean, scale=sem)

    print(f"\n{'='*100}")
    print(f"Metric = {metric}  |  n = {n} seeds {seeds}")
    print(f"{'='*100}")
    print(f"{'Algorithm':<28}{'Mean':>10}{'Std':>10}{'95% CI':>22}"
          f"{'paired t':>10}{'p-value':>10}{'Cohen d':>10}{'Sig.':>8}")
    print(f"{target_algo:<28}{target_mean:>10.2f}{target_std:>10.2f}"
          f"{'['+f'{ci_lo:.2f}, {ci_hi:.2f}'+']':>22}"
          f"{'--':>10}{'--':>10}{'--':>10}{'':>8}")

    rows = [(target_algo, target_mean, target_std, ci_lo, ci_hi, None, None, None, None)]

    for algo_name, metrics in seed_level.items():
        if algo_name == target_algo:
            continue
        vals = np.asarray(metrics[metric], dtype=float)
        mean, std = np.mean(vals), np.std(vals, ddof=1)
        sem_a = stats.sem(vals)
        lo, hi = stats.t.interval(0.95, len(vals) - 1, loc=mean, scale=sem_a) if len(vals) > 1 else (mean, mean)

        # 配对 t 检验: 同一批 seed 下 target vs 该算法
        t_stat, p_val = stats.ttest_rel(target_vals, vals)
        d = paired_cohens_d(target_vals, vals)
        sig = '***' if p_val < 0.001 else '**' if p_val < 0.01 else '*' if p_val < 0.05 else 'n.s.'

        print(f"{algo_name:<28}{mean:>10.2f}{std:>10.2f}"
              f"{'['+f'{lo:.2f}, {hi:.2f}'+']':>22}"
              f"{t_stat:>10.3f}{p_val:>10.4f}{d:>10.2f}{sig:>8}")

        rows.append((algo_name, mean, std, lo, hi, t_stat, p_val, d, sig))

    return rows


def export_markdown(rows, metric, filename):
    lines = [
        f"### Table: Multi-seed statistical validation on {metric} (n=5 independent seeds)",
        "",
        "| Algorithm | Mean | Std | 95% CI | Paired t (vs. SLA-DDQN) | p-value | Cohen's d | Sig. |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, mean, std, lo, hi, t_stat, p, d, sig in rows:
        t_str = f"{t_stat:.3f}" if t_stat is not None else "--"
        p_str = f"{p:.4f}" if p is not None else "--"
        d_str = f"{d:.2f}" if d is not None else "--"
        sig_str = sig if sig is not None else "--"
        lines.append(f"| {name} | {mean:.2f} | {std:.2f} | [{lo:.2f}, {hi:.2f}] "
                      f"| {t_str} | {p_str} | {d_str} | {sig_str} |")
    with open(filename, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines))
    print(f"\n✅ 已导出: {filename}")


if __name__ == '__main__':
    data = load_results()

    for metric in ['sla_violation_rate', 'episode_rewards']:
        rows = analyze(metric=metric, target_algo='SLA-DDQN (Ours)', data=data)
        export_markdown(rows, metric, f'multiseed_significance_{metric}.md')
