# -*- coding: utf-8 -*-
"""
零重训练统计验证脚本
用法：
1. 把你 run_7board_ultimate_comparison() 里生成的 all_results 字典
   (每个算法 -> {'episode_rewards':[...], 'sla_violation_rate':[...], ...})
   保存下来（训练完之后加一行 pickle.dump 就行），然后在这里加载。
2. 直接运行，会自动输出：
   - 每个算法的 mean / std / 95% CI
   - SLA-DDQN vs 每个基线的 Mann-Whitney U 检验 p-value
   - 一张可以直接贴进论文附录/回信的 markdown 表格
"""

import numpy as np
import pickle
from scipy import stats

# ============ 第一步：保存 all_results（在你训练脚本 run_7board_ultimate_comparison 末尾加这几行）============
"""
在你的 run_7board_ultimate_comparison() 函数最后，print_comparison_table(...) 之后加：

    with open('all_results_7board.pkl', 'wb') as f:
        pickle.dump(all_results, f)
    print("✅ 已保存 all_results，可用于统计检验")
"""

# ============ 第二步：加载并做统计检验 ============

def load_results(path='all_results_7board.pkl'):
    with open(path, 'rb') as f:
        return pickle.load(f)


def compute_ci(data, confidence=0.95):
    """计算均值的置信区间（基于 t 分布，小样本更准确）"""
    data = np.asarray(data, dtype=float)
    n = len(data)
    mean = np.mean(data)
    sem = stats.sem(data)  # 标准误
    if n > 1 and sem > 0:
        ci_low, ci_high = stats.t.interval(confidence, n - 1, loc=mean, scale=sem)
    else:
        ci_low, ci_high = mean, mean
    return mean, np.std(data), ci_low, ci_high


def significance_report(all_results, target_algo='SLA-DDQN (Ours)',
                         metric='sla_violation_rate'):
    """
    对 target_algo 和其余所有算法，在指定 metric 上做 Mann-Whitney U 检验
    （非参数检验，不假设正态分布，适合小样本高方差场景）
    """
    target_data = np.asarray(all_results[target_algo][metric], dtype=float)
    print(f"\n{'='*90}")
    print(f"显著性检验: {target_algo} vs. Baselines  |  Metric = {metric}")
    print(f"{'='*90}")
    print(f"{'Algorithm':<30}{'Mean':>10}{'Std':>10}{'95% CI':>22}{'p-value':>12}{'Sig.':>8}")

    rows = []
    for name, res in all_results.items():
        data = np.asarray(res[metric], dtype=float)
        mean, std, ci_lo, ci_hi = compute_ci(data)

        if name == target_algo:
            print(f"{name:<30}{mean:>10.2f}{std:>10.2f}{'[' + f'{ci_lo:.2f}, {ci_hi:.2f}' + ']':>22}{'--':>12}{'':>8}")
            rows.append((name, mean, std, ci_lo, ci_hi, None, None))
            continue

        # Mann-Whitney U test (双侧)
        u_stat, p_value = stats.mannwhitneyu(target_data, data, alternative='two-sided')
        sig = '***' if p_value < 0.001 else '**' if p_value < 0.01 else '*' if p_value < 0.05 else 'n.s.'

        print(f"{name:<30}{mean:>10.2f}{std:>10.2f}{'[' + f'{ci_lo:.2f}, {ci_hi:.2f}' + ']':>22}{p_value:>12.4f}{sig:>8}")
        rows.append((name, mean, std, ci_lo, ci_hi, p_value, sig))

    return rows


def export_markdown_table(rows, metric_name, filename='significance_table.md'):
    """导出可直接贴进论文/回信的 markdown 表格"""
    lines = [
        f"| Algorithm | Mean | Std | 95% CI | p-value (vs. SLA-DDQN) | Sig. |",
        f"|---|---|---|---|---|---|",
    ]
    for name, mean, std, ci_lo, ci_hi, p, sig in rows:
        p_str = f"{p:.4f}" if p is not None else "--"
        sig_str = sig if sig is not None else "--"
        lines.append(f"| {name} | {mean:.2f} | {std:.2f} | [{ci_lo:.2f}, {ci_hi:.2f}] | {p_str} | {sig_str} |")

    with open(filename, 'w', encoding='utf-8') as f:
        f.write(f"### Statistical significance on {metric_name}\n\n")
        f.write("\n".join(lines))
    print(f"\n✅ 已导出 markdown 表格: {filename}")


def multiseed_robustness_report(path='multiseed_results.pkl'):
    """
    ✅ 方案B: 读取 run_multiseed_validation() 保存的 seed 级别结果，
    报告 mean ± std across seeds (n=3)，用于证明"排名稳健，不是训练撞运气"。

    注意: n=3 个种子做假设检验(t-test/Mann-Whitney)统计功效严重不足，
    3 vs 3 几乎不可能得到有意义的显著性结论，因此这里不做 p-value 检验，
    只报告跨种子的均值/标准差和排名一致性 —— 这也是论文里应该如实
    描述的写法，避免被审稿人质疑"n=3 也敢做显著性检验"。
    """
    with open(path, 'rb') as f:
        data = pickle.load(f)

    seed_level = data['seed_level']
    seeds = data.get('seeds', None)

    print(f"\n{'='*90}")
    print(f"多种子稳健性报告 (n={len(next(iter(seed_level.values()))['sla_violation_rate'])} seeds"
          f"{f': {seeds}' if seeds else ''})")
    print(f"{'='*90}")

    lines = ["| Algorithm | Metric | Per-seed values | Mean ± Std |",
             "|---|---|---|---|"]

    for name, metrics in seed_level.items():
        print(f"\n{name}:")
        for metric, vals in metrics.items():
            mean, std = np.mean(vals), np.std(vals)
            vals_str = ", ".join(f"{v:.2f}" for v in vals)
            print(f"  {metric:<22}: [{vals_str}]  ->  {mean:.2f} ± {std:.2f}")
            lines.append(f"| {name} | {metric} | [{vals_str}] | {mean:.2f} ± {std:.2f} |")

    # 排名一致性检查（用违约率举例，越低越好）
    print(f"\n{'-'*90}")
    print("排名一致性检查 (sla_violation_rate, 每个 seed 里越低越好):")
    n_seeds = len(next(iter(seed_level.values()))['sla_violation_rate'])
    for i in range(n_seeds):
        seed_label = seeds[i] if seeds else i
        ranking = sorted(seed_level.keys(),
                          key=lambda n: seed_level[n]['sla_violation_rate'][i])
        print(f"  seed={seed_label}: {' < '.join(ranking)}")

    with open('multiseed_robustness_table.md', 'w', encoding='utf-8') as f:
        f.write("### Multi-seed robustness validation (mean ± std across independent training seeds)\n\n")
        f.write("\n".join(lines))
    print(f"\n✅ 已导出 markdown 表格: multiseed_robustness_table.md")

    return seed_level


if __name__ == '__main__':
    multiseed_robustness_report('multiseed_results.pkl')
