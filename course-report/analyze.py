"""Reproduce the course report tables and figures from the source workbook."""

import argparse
from pathlib import Path
import warnings
from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from openpyxl import load_workbook
import pandas as pd
from scipy.stats import chi2, chi2_contingency
import statsmodels.formula.api as smf
from statsmodels.stats.proportion import proportion_confint


REPORT_DIR = Path(__file__).resolve().parent
FINAL_STATES = ("successful", "failed")
ALL_STATES = (*FINAL_STATES, "canceled", "live", "suspended", "undefined")
COLORS = ("#0b6e69", "#197f79", "#48948a", "#8fb9ab")


def read_teaching_workbook(path):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Conditional Formatting extension")
        workbook = load_workbook(path, read_only=True, data_only=True)
        try:
            rows = workbook["Crowdfunding"].values
            frame = pd.DataFrame(rows, columns=[name.strip() for name in next(rows)])
        finally:
            workbook.close()
    frame = frame.rename(columns={"parent category": "parent"})
    if frame["id"].isna().any() or frame["id"].duplicated().any():
        raise ValueError("The teaching workbook must contain unique project IDs.")
    frame["launch"] = pd.to_datetime(frame["launched_at"], unit="s", utc=True)
    frame["month"] = frame["launch"].dt.month
    frame["year"] = frame["launch"].dt.year
    frame["days"] = (frame["deadline"] - frame["launched_at"]) / 86400
    if not np.isfinite(frame["days"]).all() or (frame["days"] < 0).any():
        raise ValueError("Project durations must be finite and nonnegative.")
    return frame


def usd_projects(frame, country_available):
    required = {"goal", "pledged", "outcome", "currency"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    frame = frame.copy()
    frame["outcome"] = (
        frame["outcome"].astype("string").str.strip().str.lower()
        .replace({"cancelled": "canceled", "success": "successful"})
    )
    unknown = ~frame["outcome"].isin(ALL_STATES)
    if unknown.any():
        raise ValueError(f"Unmapped project states: {frame.loc[unknown, 'outcome'].unique()}")
    keep = frame["currency"].astype("string").str.strip().str.upper().eq("USD")
    if country_available:
        keep &= frame["country"].astype("string").str.strip().str.upper().eq("US")
    frame = frame.loc[keep].copy()
    for column in ("goal", "pledged"):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
        if not np.isfinite(frame[column].to_numpy(dtype=float)).all():
            raise ValueError(f"{column} must be populated with finite amounts.")
    if (frame["goal"] <= 0).any() or (frame["pledged"] < 0).any():
        raise ValueError("Goals must be positive and pledges nonnegative.")
    frame["success"] = frame["outcome"].eq("successful").astype(int)
    frame["log_goal"] = np.log2(frame["goal"])
    frame["funding_ratio"] = frame["pledged"] / frame["goal"]
    return frame


def goal_bands(final, cuts=None):
    if cuts is None:
        cuts = final["goal"].quantile([0.25, 0.5, 0.75]).tolist()
    if len(set(cuts)) != 3:
        raise ValueError("The sample has tied quartile boundaries. Review the goal bins.")
    return cuts


def summarize(frame, cuts):
    bands = pd.cut(frame["goal"], [-np.inf, *cuts, np.inf], labels=["Q1", "Q2", "Q3", "Q4"])
    groups = frame.groupby(bands, observed=False)
    table = groups.agg(
        projects=("success", "size"),
        successful=("success", "sum"),
        success_rate=("success", "mean"),
        median_goal_usd=("goal", "median"),
        median_pledged_usd=("pledged", "median"),
        median_funding_ratio=("funding_ratio", "median"),
    )
    table["pledged_q25_usd"] = groups["pledged"].quantile(0.25)
    table["pledged_q75_usd"] = groups["pledged"].quantile(0.75)
    table["funding_ratio_q25"] = groups["funding_ratio"].quantile(0.25)
    table["funding_ratio_q75"] = groups["funding_ratio"].quantile(0.75)
    for band, row in table.iterrows():
        if row["projects"]:
            low, high = proportion_confint(
                int(row["successful"]), int(row["projects"]), method="wilson"
            )
            table.loc[band, ["rate_ci95_low", "rate_ci95_high"]] = [low, high]
    table.index.name = "goal_quartile"
    return table


def funding_charts(table, folder):
    figure, (rates, completion) = plt.subplots(1, 2, figsize=(9.6, 3.55), layout="constrained")
    figure.set_facecolor("white")
    for axis in (rates, completion):
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#e0e7eb", linewidth=0.7)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.spines["bottom"].set_color("#aab7bf")
        axis.set_xlabel("Funding goal quartile (low to high)")
        axis.tick_params(length=0)
    rate_values = table["success_rate"]
    errors = [
        (rate_values - table["rate_ci95_low"]).clip(lower=0),
        (table["rate_ci95_high"] - rate_values).clip(lower=0),
    ]
    rates.bar(table.index, rate_values, color=COLORS, width=0.6)
    rates.errorbar(table.index, rate_values, yerr=errors, fmt="none", color="#243949", capsize=3)
    rates.set_ylim(0, 1)
    rates.yaxis.set_major_formatter(PercentFormatter(1))
    rates.set_title("A   Share of projects meeting their goal", loc="left", weight="bold", pad=10)
    for i, (rate, high) in enumerate(zip(rate_values, table["rate_ci95_high"])):
        rates.text(i, high + 0.027, f"{rate:.1%}", ha="center", fontsize=9, color="#243949")

    ratios = table["median_funding_ratio"]
    max_ratio = float(ratios.max())
    completion.bar(table.index, ratios, color=COLORS, width=0.6)
    completion.set_title("B   Median share of goal raised", loc="left", weight="bold", pad=10)
    completion.set_ylim(0, max(max_ratio * 1.22, 0.01))
    completion.yaxis.set_major_formatter(PercentFormatter(1))
    if completion.get_ylim()[1] >= 1:
        completion.axhline(1, color="#536673", linestyle="--", linewidth=1.0)
    for i, value in enumerate(ratios):
        completion.text(i, value + max_ratio * 0.03, f"{value:.2%}", ha="center",
                        fontsize=9, color="#243949")
    figure.savefig(folder / "funding-outcomes.png", dpi=220, facecolor="white")
    plt.close(figure)


def funding_flow(folder):
    figure, axis = plt.subplots(figsize=(9.6, 2.1))
    axis.set(xlim=(0, 10), ylim=(0, 2.3))
    axis.axis("off")
    boxes = [
        (1.0, 1.15, "Creator sets a goal\nand a deadline", "#e8eff3", "#233a4a"),
        (3.3, 1.15, "Backers make\npledges", "#e8eff3", "#233a4a"),
        (5.6, 1.15, "At the deadline\nis the goal met?", "#17344a", "white"),
        (8.65, 1.78, "Yes: collect pledges\nFees affect net payout", "#d9efe8", "#17423b"),
        (8.65, 0.51, "No: pledges\nare not collected", "#f3e8dd", "#634531"),
    ]
    for x, y, label, fill, ink in boxes:
        axis.text(x, y, label, ha="center", va="center", fontsize=11, color=ink,
                  bbox={"boxstyle": "round,pad=0.65", "facecolor": fill, "edgecolor": fill})
    for x1, y1, x2, y2 in (
        (1.99, 1.15, 2.53, 1.15), (4.04, 1.15, 4.72, 1.15),
        (6.50, 1.29, 7.56, 1.67), (6.50, 1.01, 7.72, 0.61),
    ):
        axis.annotate("", (x2, y2), (x1, y1),
                      arrowprops={"arrowstyle": "-|>", "color": "#596875", "lw": 1.4})
    figure.savefig(folder / "funding-mechanism.png", dpi=220, bbox_inches="tight", pad_inches=0.1)
    plt.close(figure)


def model_checks(final, with_canceled):
    parent_counts = final.groupby("parent")["success"].agg(["sum", "size"])
    # Sparse single-outcome categories cause separation in ordinary logistic regression.
    estimable = parent_counts.index[
        (parent_counts["sum"] > 0) & (parent_counts["sum"] < parent_counts["size"])
    ]
    common = final[final["parent"].isin(estimable)]
    broad = with_canceled[with_canceled["parent"].isin(estimable)]
    base = "success ~ log_goal + days + C(month)"
    adjusted = base + " + C(parent)"
    specifications = [
        ("时长＋月份", common, base),
        ("再控制主类别", common, adjusted),
        ("再控制上线年份", common, adjusted + " + C(year)"),
        ("主类别调整，取消计为未成功", broad, adjusted),
    ]
    summary = []
    for label, sample, formula in specifications:
        result = smf.logit(formula, data=sample).fit(disp=False, maxiter=100)
        if not result.mle_retvals["converged"]:
            raise RuntimeError(f"Logit did not converge: {label}")
        lower, upper = np.exp(result.conf_int().loc["log_goal"])
        summary.append((label, int(result.nobs), np.exp(result.params["log_goal"]), lower, upper))
        if label == "再控制主类别":
            linear = result
    spline = smf.logit(
        "success ~ bs(log_goal, df=4) + days + C(month) + C(parent)", data=common
    ).fit(disp=False, maxiter=100)
    if not spline.mle_retvals["converged"]:
        raise RuntimeError("Spline logit did not converge.")
    statistic = 2 * (spline.llf - linear.llf)
    degrees = int(spline.df_model - linear.df_model)
    return summary, statistic, degrees, chi2.sf(statistic, degrees), len(final) - len(common)


def markdown_table(table, cuts):
    labels = [f"≤ {cuts[0]:,.0f}", f"({cuts[0]:,.0f}, {cuts[1]:,.0f}]",
              f"({cuts[1]:,.0f}, {cuts[2]:,.0f}]", f"> {cuts[2]:,.0f}"]
    lines = [
        "| 目标额（美元） | 项目数 | 成功数 | 达标率（95% CI） | 目标完成比例中位数 | 认缴额中位数（美元） |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, row in zip(labels, table.itertuples()):
        lines.append(f"| {label} | {row.projects} | {row.successful} | {row.success_rate:.1%}"
                     f"（{row.rate_ci95_low:.1%}–{row.rate_ci95_high:.1%}）"
                     f" | {row.median_funding_ratio:.2%}"
                     f" | {row.median_pledged_usd:,.2f} |")
    return "\n".join(lines)


def analyze_teaching(path, folder):
    raw = read_teaching_workbook(path)
    full_final = raw[raw["outcome"].isin(FINAL_STATES)].copy()
    usd = usd_projects(raw, country_available=True)
    final = usd[usd["outcome"].isin(FINAL_STATES)]
    with_canceled = usd[usd["outcome"].isin((*FINAL_STATES, "canceled"))]
    cuts = goal_bands(final)
    main = summarize(final, cuts)
    sensitive = summarize(with_canceled, cuts)
    main.to_csv(folder / "goal-quartiles.csv", float_format="%.8f")
    test = chi2_contingency(np.c_[main["successful"], main["projects"] - main["successful"]])
    month_test = chi2_contingency(pd.crosstab(full_final["month"], full_final["outcome"]))
    rows, lr, df, pvalue, excluded = model_checks(final, with_canceled)
    threshold = full_final["pledged"].ge(full_final["goal"])
    mismatches = int((threshold != full_final["outcome"].eq("successful")).sum())

    parts = [
        "# 教学样本复算结果",
        f"主样本为美国美元项目中的成功和失败记录（{len(final)} 条）。"
        f"纳入取消后为 {len(with_canceled)} 条，仍沿用主样本的金额边界。",
        "每个项目的目标完成比例为最终认缴额除以本项目目标额。按组汇报项目比例的中位数，"
        "其中 100% 表示刚好达到目标。达标率衡量该组被判为成功的项目占比。",
        "## 目标额分组",
        markdown_table(main, cuts),
        "## 取消计为未成功",
        markdown_table(sensitive, cuts),
        f"全样本 {len(full_final)} 条成败记录中，达标规则与项目状态不一致的记录数为 {mismatches}。"
        f"目标额四分位与达标状态的卡方统计量为 {test.statistic:.2f}（p={test.pvalue:.3g}）。"
        f"全样本月份检验 p={month_test.pvalue:.3f}。",
        "## 类别内比较",
        "用总体分组边界比较样本最大的三个主类别。",
        "| 类别 | 最低组成功数/项目数 | 最高组成功数/项目数 | 目标完成比例中位数（最低 → 最高） |",
        "|---|---:|---:|---:|",
    ]
    for name in final["parent"].value_counts().head(3).index:
        grouped = summarize(final[final["parent"].eq(name)], cuts)
        lo, hi = grouped.loc["Q1"], grouped.loc["Q4"]
        parts[-1] += (
            f"\n| {name} | {int(lo.successful)}/{int(lo.projects)} | {int(hi.successful)}/{int(hi.projects)}"
            f" | {lo.median_funding_ratio:.2%} → {hi.median_funding_ratio:.2%} |"
        )
    parts.extend([
        "## 回归检查",
        f"基准与调整模型使用共同样本。只有单一结果的类别共 {excluded} 条记录，未纳入普通 Logistic 估计。",
        "| 控制项 | 项目数 | 目标额翻倍的胜算比 | 95% CI |\n|---|---:|---:|---:|"
        + "".join(f"\n| {name} | {n} | {odds:.3f} | {lo:.3f}–{hi:.3f} |"
                  for name, n, odds, lo, hi in rows),
        f"同一样本、同一控制项下，样条模型相对线性对数目标额模型的似然比检验为 "
        f"χ²({df})={lr:.2f}，p={pvalue:.3g}。该比较衡量样本内拟合。",
    ])
    (folder / "results.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    funding_charts(main, folder)
    funding_flow(folder)
    print(f"Teaching sample: {len(final)} projects, from {len(raw)} source rows.")


def read_public_snapshot(path):
    columns = ["ID", "country", "currency", "main_category", "state", "goal", "pledged"]
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive, archive.open("ks-projects-201801.csv") as source:
            frame = pd.read_csv(source, usecols=columns)
    else:
        frame = pd.read_csv(path, usecols=columns)
    technology = frame.loc[frame["main_category"].eq("Technology")]
    return technology.rename(columns={"ID": "id", "state": "outcome"}), len(frame)


def analyze_external(frame, folder, title, source_label, source_rows, include_fixed_bands):
    if "id" in frame and (frame["id"].isna().any() or frame["id"].duplicated().any()):
        raise ValueError("External project IDs must be present and unique if supplied.")
    has_country = "country" in frame
    usd = usd_projects(frame, country_available=has_country)
    final = usd[usd["outcome"].isin(FINAL_STATES)]
    if final["success"].nunique() != 2:
        raise ValueError("The external USD sample needs both successful and failed projects.")
    mismatch = final["pledged"].ge(final["goal"]).ne(final["success"].eq(1))
    if mismatch.any():
        raise ValueError(f"{mismatch.sum()} external rows disagree with the goal threshold. "
                         "Verify the amounts, currency and state definitions before comparing.")
    cuts = goal_bands(final)
    table = summarize(final, cuts)
    if table["projects"].eq(0).any():
        raise ValueError("One or more external goal bands are empty. Review sample size and ties.")
    table.to_csv(folder / "goal-quartiles.csv", float_format="%.8f")
    scope = "美国美元项目" if has_country else "美元项目（无国家字段）"
    parts = [
        f"# {title}",
        f"数据来源为 {source_label}。源文件共 {source_rows:,} 条。"
        f"分析范围为{scope}中的成功或失败项目，共 {len(final):,} 条。"
        f"成功数为 {final['success'].sum():,}。另有 {len(usd) - len(final):,} 条同口径项目"
        "处于取消、暂停、进行中或未知状态，未进入分母。金额采用同币种的原始字段。",
        "每个项目的目标完成比例为最终认缴额除以本项目目标额，再按组取中位数。",
        "## 按本样本的四分位分组",
        markdown_table(table, cuts),
    ]
    if include_fixed_bands:
        teaching_cuts = [3900, 7750, 71175]
        fixed = summarize(final, teaching_cuts)
        parts.extend([
            "## 沿用教学样本的金额分界",
            "固定分界便于对照名义美元金额。样本的年份和行业构成不同。",
            markdown_table(fixed, teaching_cuts),
        ])
    external = "\n\n".join(parts) + "\n"
    (folder / "results.md").write_text(external, encoding="utf-8")
    funding_charts(table, folder)
    print(f"External sample: {len(final)} projects, from {len(frame)} source rows.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--workbook", type=Path, help="Teaching workbook (.xlsx)")
    inputs.add_argument("--ieee-csv", type=Path, help="IEEE campaign rows mapped to documented fields")
    inputs.add_argument("--kickstarter-snapshot", type=Path,
                        help="Public Kaggle ZIP or its ks-projects-201801.csv file")
    parser.add_argument("--out", type=Path, help="Output directory")
    args = parser.parse_args()
    default_out = REPORT_DIR / "results"
    if args.kickstarter_snapshot:
        default_out /= "kickstarter-2018"
    if args.ieee_csv:
        default_out = REPORT_DIR / "external-results"
    out = args.out or default_out
    out.mkdir(parents=True, exist_ok=True)
    if args.ieee_csv:
        frame = pd.read_csv(args.ieee_csv, encoding="utf-8-sig")
        analyze_external(frame, out, "IEEE 数据复核", "映射后的 IEEE 项目 CSV", len(frame), True)
    elif args.kickstarter_snapshot:
        frame, total = read_public_snapshot(args.kickstarter_snapshot)
        analyze_external(frame, out, "公开 Kickstarter 快照复核",
                         "Kaggle Kickstarter Projects 的 2018-01 快照（Technology）", total, True)
    else:
        workbook = args.workbook or REPORT_DIR.parent / "Copy of CrowdfundingBook.xlsx"
        analyze_teaching(workbook, out)


if __name__ == "__main__":
    main()
