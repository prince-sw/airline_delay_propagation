import pandas as pd
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss
import matplotlib.pyplot as plt


INPUT_FILE = "delay_risk_predictions.csv"

df = pd.read_csv(INPUT_FILE)

prob_cols = [
    "prob_delay_gt_15",
    "prob_delay_gt_30",
    "prob_delay_gt_45",
    "prob_delay_gt_60",
    "prob_delay_gt_90",
]

target_cols = [
    "target_delay_gt_15",
    "target_delay_gt_30",
    "target_delay_gt_45",
    "target_delay_gt_60",
    "target_delay_gt_90",
]


# =====================================================
# 1. Basic risk-profile sanity check
# =====================================================

print("\nRisk probability summary")
print("========================")

print(df[prob_cols].describe())


# Check monotonicity:
# P(>15) should be >= P(>30) >= P(>45) >= P(>60) >= P(>90)
violations = 0

for i in range(len(prob_cols) - 1):
    violations += (df[prob_cols[i]] < df[prob_cols[i + 1]]).sum()

print(f"\nMonotonicity violations: {violations}")

if violations == 0:
    print("Good: risk profile probabilities are monotonic.")
else:
    print("Warning: some probabilities are not monotonic.")


# =====================================================
# 2. Show highest-risk examples
# =====================================================

print("\nTop 20 highest-risk rows for delay > 60")
print("=======================================")

cols_to_show = [
    "FL_DATE_i",
    "TAIL_NUM",
    "carrier",
    "route_i",
    "route_j",
    "upstream_arr_delay_min",
    "scheduled_turnaround_min",
    "actual_available_turnaround_min",
    "turnaround_pressure_min",
    "downstream_dep_delay_min",
] + prob_cols

top_risk = df.sort_values("prob_delay_gt_60", ascending=False)[cols_to_show].head(20)

print(top_risk.to_string(index=False))


# Save top risk cases
top_risk.to_csv("top_20_high_risk_cases.csv", index=False)


# =====================================================
# 3. Compare predicted risk buckets with actual outcome
# =====================================================

print("\nCalibration table for P(delay > 60)")
print("===================================")

risk_col = "prob_delay_gt_60"
target_col = "target_delay_gt_60"

df["risk_bucket_60"] = pd.qcut(
    df[risk_col],
    q=10,
    duplicates="drop"
)

calibration_table = df.groupby("risk_bucket_60").agg(
    row_count=(target_col, "count"),
    avg_predicted_risk=(risk_col, "mean"),
    actual_event_rate=(target_col, "mean"),
    avg_actual_delay=("downstream_dep_delay_min", "mean"),
).reset_index()

print(calibration_table.to_string(index=False))

calibration_table.to_csv("calibration_table_delay_gt_60.csv", index=False)


# =====================================================
# 4. Plot calibration curves for all thresholds
# =====================================================

for prob_col, target_col in zip(prob_cols, target_cols):
    y_true = df[target_col]
    y_prob = df[prob_col]

    brier = brier_score_loss(y_true, y_prob)

    frac_pos, mean_pred = calibration_curve(
        y_true,
        y_prob,
        n_bins=10,
        strategy="quantile"
    )

    plt.figure(figsize=(7, 6))
    plt.plot(mean_pred, frac_pos, marker="o", label=f"{target_col}")
    plt.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
    plt.xlabel("Average predicted probability")
    plt.ylabel("Actual event rate")
    plt.title(f"Calibration Curve: {target_col}\nBrier Score = {brier:.4f}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    output_plot = f"calibration_{target_col}.png"
    plt.savefig(output_plot, dpi=150)
    plt.close()

    print(f"Saved calibration plot: {output_plot}")


# =====================================================
# 5. Save readable risk-profile sample
# =====================================================

sample = df[cols_to_show].sample(50, random_state=42)
sample.to_csv("random_50_risk_profiles.csv", index=False)

print("\nSaved:")
print("- top_20_high_risk_cases.csv")
print("- calibration_table_delay_gt_60.csv")
print("- random_50_risk_profiles.csv")
print("- calibration plots for each target")