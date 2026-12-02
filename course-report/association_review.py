"""Reproduce the unadjusted chi-square tables displayed in the HTML report."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from analyze import read_teaching_workbook, usd_projects


HERE = Path(__file__).resolve().parent


def chi_square(frame, factor, outcome, label):
    observed = pd.crosstab(frame[factor], frame[outcome])
    statistic, pvalue, degrees, expected = chi2_contingency(observed, correction=False)
    n = int(observed.to_numpy().sum())
    return {
        "comparison": label, "n": n, "chi_square": statistic,
        "degrees_of_freedom": degrees, "p_value": pvalue,
        # Some very small tail probabilities underflow to zero in double precision.
        "p_display": "<0.001" if pvalue < .001 else f"{pvalue:.3f}",
        "cramers_v": np.sqrt(statistic / (n * min(observed.shape[0] - 1,
                                                  observed.shape[1] - 1))),
        "minimum_expected_count": float(expected.min()),
        "expected_counts_below_5": int((expected < 5).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="2018-01 CSV or Kaggle archive ZIP")
    args = parser.parse_args()
    raw = read_teaching_workbook(HERE.parent / "Copy of CrowdfundingBook.xlsx")
    teaching = usd_projects(raw, country_available=True)
    teaching = teaching[teaching["outcome"].isin(["successful", "failed"])].copy()
    teaching["quartile"] = pd.cut(teaching["goal"],
                                   [-np.inf, 3900, 7750, 71175, np.inf],
                                   labels=["Q1", "Q2", "Q3", "Q4"])
    columns = ["country", "currency", "main_category", "category", "state", "launched", "goal"]
    if args.snapshot.suffix.lower() == ".zip":
        with ZipFile(args.snapshot) as archive, archive.open("ks-projects-201801.csv") as source:
            real = pd.read_csv(source, usecols=columns)
    else:
        real = pd.read_csv(args.snapshot, usecols=columns)
    real = real[real["country"].eq("US") & real["currency"].eq("USD")
                & real["main_category"].eq("Technology")
                & real["state"].isin(["successful", "failed"])].copy()
    real["month"] = pd.to_datetime(real["launched"]).dt.month
    cuts = real["goal"].quantile([.25, .5, .75]).tolist()
    real["quartile"] = pd.cut(real["goal"], [-np.inf, *cuts, np.inf],
                              labels=["Q1", "Q2", "Q3", "Q4"])
    full_final = raw[raw["outcome"].isin(["successful", "failed"])]
    comparisons = [
        chi_square(teaching, "quartile", "outcome", "Teaching US USD: goal quartile"),
        chi_square(teaching[teaching["parent"].ne("journalism")], "parent", "outcome",
                   "Teaching US USD: parent category, excluding journalism (n=4)"),
        chi_square(teaching, "month", "outcome", "Teaching US USD: launch month"),
        chi_square(full_final, "month", "outcome", "Teaching all countries: launch month"),
        chi_square(real, "quartile", "state", "Technology US USD: own goal quartile"),
        chi_square(real, "category", "state", "Technology US USD: subcategory"),
        chi_square(real, "month", "state", "Technology US USD: launch month"),
    ]
    out = HERE / "results" / "association-review"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(comparisons).to_csv(out / "unadjusted-tests.csv", index=False)
    observed = pd.crosstab(teaching["quartile"], teaching["outcome"])[["successful", "failed"]]
    _, _, _, expected = chi2_contingency(observed, correction=False)
    table = observed.rename(columns={"successful": "observed_success",
                                     "failed": "observed_failed"}).copy()
    table["expected_success_under_independence"] = expected[:, 0]
    table["expected_failed_under_independence"] = expected[:, 1]
    table.to_csv(out / "teaching-goal-observed-expected.csv")
    for factor in ["quartile", "category", "month"]:
        counts = pd.crosstab(real[factor], real["state"])[["successful", "failed"]]
        counts["projects"] = counts["successful"] + counts["failed"]
        counts["success_rate"] = counts["successful"] / counts["projects"]
        counts.to_csv(out / f"technology-{factor}-counts.csv")
    print(f"Reproduced {len(comparisons)} unadjusted tests and the four-group example.")


if __name__ == "__main__":
    main()
