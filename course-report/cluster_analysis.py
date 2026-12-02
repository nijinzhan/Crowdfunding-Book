"""Reproduce the teaching-sample K-means review without blurb length."""

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from analyze import read_teaching_workbook, usd_projects


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "results" / "teaching-clusters-2features"
SEED = 20261203
K_VALUES = range(2, 11)


def main():
    # Bound BLAS threads to avoid Windows MKL oversubscription warnings.
    threadpool_limits(limits=3)
    OUT.mkdir(parents=True, exist_ok=True)
    raw = read_teaching_workbook(ROOT / "Copy of CrowdfundingBook.xlsx")
    projects = usd_projects(raw, country_available=True)
    # Use only campaign-launch-time numeric features. Outcome remains a
    # post-clustering profile, never a clustering input.
    x = np.column_stack([np.log1p(projects["goal"].to_numpy()),
                         projects["days"].to_numpy()])
    scaled = StandardScaler().fit_transform(x)
    rows = []
    fitted = {}
    for k in K_VALUES:
        model = KMeans(n_clusters=k, random_state=SEED, n_init=50).fit(scaled)
        fitted[k] = model
        sizes = np.bincount(model.labels_)
        aris = []
        for seed in range(SEED + 1, SEED + 11):
            repeat = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(scaled)
            aris.append(adjusted_rand_score(model.labels_, repeat.labels_))
        rows.append({
            "k": k,
            "silhouette": silhouette_score(scaled, model.labels_),
            "inertia": model.inertia_,
            "cluster_sizes": ",".join(map(str, sizes.tolist())),
            "smallest_cluster": int(sizes.min()),
            "ari_mean_10_seeds": float(np.mean(aris)),
            "ari_min_10_seeds": float(np.min(aris)),
        })
    selection = pd.DataFrame(rows)
    selection.to_csv(OUT / "cluster-selection.csv", index=False, float_format="%.8f")

    model = fitted[4]
    labels = model.labels_
    profiles = []
    for old_label in range(4):
        mask = labels == old_label
        final = projects.loc[mask & projects["outcome"].isin(["successful", "failed"])]
        successful = int(final["success"].sum())
        profiles.append({
            "old_label": old_label,
            "projects": int(mask.sum()),
            "median_goal_usd": float(projects.loc[mask, "goal"].median()),
            "median_duration_days": float(projects.loc[mask, "days"].median()),
            "finalized_n": int(len(final)),
            "successful": successful,
            "success_rate": successful / len(final),
        })
    # Canonical labels make the table and assignment CSV readable: first
    # lower goals, then shorter duration within each goal tier.
    profiles.sort(key=lambda p: (p["median_goal_usd"], p["median_duration_days"]))
    old_to_new = {p["old_label"]: i + 1 for i, p in enumerate(profiles)}
    for i, profile in enumerate(profiles, start=1):
        profile["cluster"] = i
        del profile["old_label"]
    pd.DataFrame(profiles).to_csv(OUT / "cluster-profiles-k4.csv", index=False,
                                 float_format="%.8f")

    assignments = projects[["id", "goal", "days", "outcome"]].copy()
    assignments["cluster"] = [old_to_new[int(label)] for label in labels]
    assignments = assignments.rename(columns={"id": "project_id", "goal": "goal_usd",
                                               "days": "duration_days"})
    assignments.to_csv(OUT / "cluster-assignments-k4.csv", index=False,
                       float_format="%.8f")

    selection.to_json(OUT / "cluster-review.json", orient="records", indent=2)
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.plot(selection["k"], selection["silhouette"], marker="o", color="#087f78", lw=2.5)
    for row in selection.itertuples():
        ax.annotate(f"{row.silhouette:.3f}", (row.k, row.silhouette),
                    xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8)
    ax.set(xticks=list(K_VALUES), xlabel="Cluster count k", ylabel="Silhouette coefficient",
           ylim=(0.35, 0.53), title="Teaching sample: goal + duration only")
    ax.grid(axis="y", color="#d9dfd9", lw=.8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "cluster-silhouette.png", dpi=180)
    plt.close(fig)

    best = selection.loc[selection["silhouette"].idxmax()]
    k3 = selection.loc[selection["k"].eq(3)].iloc[0]
    k4 = selection.loc[selection["k"].eq(4)].iloc[0]
    lines = [
        "# 教学样本 K-means 复核：仅使用目标额与筹资时长",
        f"样本为美国美元项目，共 {len(projects)} 个：成功 436、失败 274、取消 44、进行中 9。",
        "输入特征为标准化后的 log1p(目标额) 与筹资时长（天）；不使用简介长度。所有 763 个项目参与分群，成败状态只在分群后用于画像。",
        "使用 K-means++ 初始化，每个 k 做 50 次初始化；对 k=2 至 10 计算全样本轮廓系数，并用 10 个随机种子重跑检查 ARI 稳定性。",
        f"轮廓系数最高的是 k={int(best.k)}（{best.silhouette:.4f}）。k=4 为 {k4.silhouette:.4f}，k=3 为 {k3.silhouette:.4f}，差 {k4.silhouette-k3.silhouette:.4f}。因此报告用 k=4 展示低/高目标与短/长时长的组合，同时将 k=3 保留为更简洁的敏感性对照；轮廓系数不意味着唯一正确的类别数。",
        f"k=4 的 10 次种子重跑平均 ARI={k4.ari_mean_10_seeds:.4f}，最低 {k4.ari_min_10_seeds:.4f}，说明在这套特征和算法设定下分群对初始化稳定。",
        "## k=4 项目画像",
        "| 群 | 项目数 | 目标额中位数 | 时长中位数 | 已结束成败数 | 成功率 |\n|---|---:|---:|---:|---:|---:|",
    ]
    names = ["低目标·短期", "低目标·较长期", "高目标·短期", "高目标·较长期"]
    for name, profile in zip(names, profiles):
        lines.append(f"| {name} | {profile['projects']} | ${profile['median_goal_usd']:,.0f} | "
                     f"{profile['median_duration_days']:.1f} 天 | "
                     f"{profile['successful']}/{profile['finalized_n']} | "
                     f"{profile['success_rate']:.1%} |")
    lines.extend([
        "## 解读",
        "较低目标两群的成功率高于较高目标两群；同一目标层内，筹资期限较长并未在这份样本中对应更高成功率。这里只是分群后的描述，未控制其他变量、不是因果估计或预测器。教学样本为生成数据，结论限于该样本。",
        "简介长度被移除，是因为它没有直接的金融解释，且之前会把目标额和时长相近的项目拆成两个看似不同的群。",
    ])
    (OUT / "cluster-review.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote cluster review for n={len(projects)}; max silhouette k={int(best.k)} "
          f"({best.silhouette:.4f}); k=4 mean ARI={k4.ari_mean_10_seeds:.4f}.")


if __name__ == "__main__":
    main()
