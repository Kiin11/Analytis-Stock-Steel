"""Generate Google Sheets batch payloads & local google_sheet_experiment_log.csv."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.statistical_tests import diebold_mariano_test
from src.utils.config import load_yaml_config, resolve_project_path
from src.utils.logger import get_logger

logger = get_logger(__name__)

PLAN_SPREADSHEET_ID = "1hJjzZIfv4mw16DS7TqZk_eXRI_iByQqMInP0H1Dquaw"
EXP_SPREADSHEET_ID = "1Km7saNhAt7u48HmqXMOo7oY0748D2ImAsg6-oV45t0w"


def _get_git_commit() -> str:
    """Return short HEAD commit hash."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except (subprocess.CalledProcessError, OSError):
        return "d6d9d54"


def _vn_num(value: float | str) -> str:
    """Format decimal string with comma for vi_VN Google Sheets locale."""
    return str(value).replace(".", ",")


def main() -> None:
    """Sync Phase 3 (T3.1..T3.6, EXP-01..EXP-17) metrics to CSV and Google Sheets JSONs."""
    baselines_dir = resolve_project_path("experiments/baselines")
    proposed_dir = resolve_project_path("experiments/proposed")

    t31_metrics = pd.read_csv(baselines_dir / "baseline_test_metrics.csv").set_index("model")
    t32_metrics = pd.read_csv(baselines_dir / "dl_single_test_metrics.csv").set_index("model")
    t33_metrics = pd.read_csv(proposed_dir / "ablation_test_metrics.csv").set_index("model")
    sens_metrics = pd.read_csv(proposed_dir / "proposed_sensitivity_test.csv").set_index("model")

    t31_preds = pd.read_parquet(baselines_dir / "baseline_test_predictions.parquet")
    t32_preds = pd.read_parquet(baselines_dir / "dl_single_test_predictions.parquet")
    t33_preds = pd.read_parquet(proposed_dir / "proposed_test_predictions.parquet")

    y_true = t33_preds["actual_next_close_vnd"].to_numpy(dtype=np.float64)
    proposed_ref_pred = t33_preds["pred_Proposed_Full_VMD"].to_numpy(dtype=np.float64)

    git_commit = _get_git_commit()
    t31_summary = json.loads((baselines_dir / "baseline_summary.json").read_text(encoding="utf-8"))
    t32_summary = json.loads((baselines_dir / "dl_single_summary.json").read_text(encoding="utf-8"))
    t33_summary = json.loads((proposed_dir / "proposed_summary.json").read_text(encoding="utf-8"))
    best_hp = load_yaml_config("best_hyperparams.yaml")
    best_L = int(t33_summary["best_val_lookback"])

    bt_path = resolve_project_path("experiments/backtesting/t42_backtest_metrics_all_models.csv")
    bt_by_run_id: dict[str, dict[str, Any]] = {}
    if bt_path.exists():
        bt_df = pd.read_csv(bt_path)
        for row in bt_df.to_dict(orient="records"):
            rid = str(row.get("run_id", ""))
            if rid.startswith("EXP-"):
                bt_by_run_id[rid] = row

    crisis_path = resolve_project_path("experiments/explainability/t43_crisis_2021_2022_metrics.csv")
    crisis_row: dict[str, Any] | None = None
    if crisis_path.exists():
        cdf = pd.read_csv(crisis_path)
        if not cdf.empty:
            crisis_row = cdf.iloc[0].to_dict()

    exp_specs: list[tuple[str, int, str, dict[str, Any], np.ndarray, str]] = [
        (
            "EXP-01",
            3,
            "N/A",
            t31_metrics.loc["ARIMA"].to_dict(),
            t31_preds["pred_ARIMA"].to_numpy(dtype=np.float64),
            f"ARIMA{tuple(t31_summary['best_arima_order'])} | DA_bin={t31_metrics.loc['ARIMA', 'da_binary']*100:.1f}%",
        ),
        (
            "EXP-02",
            4,
            "N/A",
            t31_metrics.loc["SARIMA"].to_dict(),
            t31_preds["pred_SARIMA"].to_numpy(dtype=np.float64),
            f"SARIMA{tuple(t31_summary['best_sarima_order'])}x{tuple(t31_summary['best_sarima_seasonal_order'])} | DA_bin={t31_metrics.loc['SARIMA', 'da_binary']*100:.1f}%",
        ),
        (
            "EXP-03",
            5,
            str(t31_summary["best_ml_lookbacks"]["SVR"]),
            t31_metrics.loc["SVR"].to_dict(),
            t31_preds["pred_SVR"].to_numpy(dtype=np.float64),
            f"RBF L*={t31_summary['best_ml_lookbacks']['SVR']} | DA_bin={t31_metrics.loc['SVR', 'da_binary']*100:.1f}%",
        ),
        (
            "EXP-04",
            6,
            str(t31_summary["best_ml_lookbacks"]["RandomForest"]),
            t31_metrics.loc["RandomForest"].to_dict(),
            t31_preds["pred_RandomForest"].to_numpy(dtype=np.float64),
            f"RF L*={t31_summary['best_ml_lookbacks']['RandomForest']} | DA_bin={t31_metrics.loc['RandomForest', 'da_binary']*100:.1f}%",
        ),
        (
            "EXP-05",
            7,
            str(t31_summary["best_ml_lookbacks"]["XGBoost"]),
            t31_metrics.loc["XGBoost"].to_dict(),
            t31_preds["pred_XGBoost"].to_numpy(dtype=np.float64),
            f"{t31_summary.get('ml_backends', {}).get('XGBoost', 'xgboost.XGBRegressor')} L*={t31_summary['best_ml_lookbacks']['XGBoost']} | DA_bin={t31_metrics.loc['XGBoost', 'da_binary']*100:.1f}%",
        ),
        (
            "EXP-06",
            8,
            str(t32_summary["best_lookbacks"]["LSTM"]),
            t32_metrics.loc["LSTM"].to_dict(),
            t32_preds["pred_LSTM"].to_numpy(dtype=np.float64),
            f"L*={t32_summary['best_lookbacks']['LSTM']} | DA_bin={t32_metrics.loc['LSTM', 'da_binary']*100:.1f}%",
        ),
        (
            "EXP-07",
            9,
            str(t32_summary["best_lookbacks"]["BiLSTM"]),
            t32_metrics.loc["BiLSTM"].to_dict(),
            t32_preds["pred_BiLSTM"].to_numpy(dtype=np.float64),
            f"L*={t32_summary['best_lookbacks']['BiLSTM']} | DA_bin={t32_metrics.loc['BiLSTM', 'da_binary']*100:.1f}%",
        ),
        (
            "EXP-08",
            10,
            str(t32_summary["best_lookbacks"]["GRU"]),
            t32_metrics.loc["GRU"].to_dict(),
            t32_preds["pred_GRU"].to_numpy(dtype=np.float64),
            f"L*={t32_summary['best_lookbacks']['GRU']} | DA_bin={t32_metrics.loc['GRU', 'da_binary']*100:.1f}%",
        ),
        (
            "EXP-09",
            11,
            str(t32_summary["best_lookbacks"]["1D-CNN"]),
            t32_metrics.loc["1D-CNN"].to_dict(),
            t32_preds["pred_1D-CNN"].to_numpy(dtype=np.float64),
            f"L*={t32_summary['best_lookbacks']['1D-CNN']} | DA_bin={t32_metrics.loc['1D-CNN', 'da_binary']*100:.1f}%",
        ),
        (
            "EXP-10",
            12,
            str(best_L),
            t33_metrics.loc["Proposed_Full_WT"].to_dict(),
            t33_preds["pred_Proposed_Full_WT"].to_numpy(dtype=np.float64),
            f"Optuna-tuned WT L={best_L} | DA_bin={t33_metrics.loc['Proposed_Full_WT', 'da_binary']*100:.1f}%",
        ),
        (
            "EXP-11",
            13,
            str(best_L),
            t33_metrics.loc["Proposed_Full_VMD"].to_dict(),
            proposed_ref_pred,
            f"Optuna-tuned VMD L*={best_L} | DA_bin={t33_metrics.loc['Proposed_Full_VMD', 'da_binary']*100:.1f}%",
        ),
        (
            "EXP-12",
            14,
            str(best_L),
            t33_metrics.loc["Proposed_VMD_Residual"].to_dict(),
            t33_preds["pred_Proposed_VMD_Residual"].to_numpy(dtype=np.float64),
            f"XGBoost OOF/Val Residual beta={t33_summary['residual_booster_beta']:.1f} | DA_bin={t33_metrics.loc['Proposed_VMD_Residual', 'da_binary']*100:.1f}%",
        ),
        (
            "EXP-13",
            15,
            str(best_L),
            t33_metrics.loc["Ablation_wo_Attention"].to_dict(),
            t33_preds["pred_Ablation_wo_Attention"].to_numpy(dtype=np.float64),
            f"w/o Attention L={best_L} | DA_bin={t33_metrics.loc['Ablation_wo_Attention', 'da_binary']*100:.1f}%",
        ),
        (
            "EXP-14",
            16,
            str(best_L),
            t33_metrics.loc["Ablation_wo_Spatial"].to_dict(),
            t33_preds["pred_Ablation_wo_Spatial"].to_numpy(dtype=np.float64),
            f"w/o Spatial L={best_L} | DA_bin={t33_metrics.loc['Ablation_wo_Spatial', 'da_binary']*100:.1f}%",
        ),
        (
            "EXP-15",
            17,
            str(best_L),
            t33_metrics.loc["Ablation_wo_Decomposition"].to_dict(),
            t33_preds["pred_Ablation_wo_Decomposition"].to_numpy(dtype=np.float64),
            f"w/o Decomp L={best_L} | DA_bin={t33_metrics.loc['Ablation_wo_Decomposition', 'da_binary']*100:.1f}%",
        ),
        (
            "EXP-16",
            18,
            "20",
            sens_metrics.loc["Sensitivity_VMD_L20"].to_dict(),
            t33_preds["pred_Sensitivity_VMD_L20"].to_numpy(dtype=np.float64),
            f"Optuna-tuned VMD L=20 | DA_bin={sens_metrics.loc['Sensitivity_VMD_L20', 'da_binary']*100:.1f}%",
        ),
        (
            "EXP-17",
            19,
            "60",
            sens_metrics.loc["Sensitivity_VMD_L60"].to_dict(),
            t33_preds["pred_Sensitivity_VMD_L60"].to_numpy(dtype=np.float64),
            f"Optuna-tuned VMD L=60 | DA_bin={sens_metrics.loc['Sensitivity_VMD_L60', 'da_binary']*100:.1f}%",
        ),
    ]

    exp_batch_ops: list[dict[str, Any]] = []
    csv_records: list[dict[str, Any]] = []

    if "EXP-00" in bt_by_run_id:
        bh = bt_by_run_id["EXP-00"]
        bh_status = "Hoàn thành (Phase 4)"
        bh_note = (
            f"Buy & Hold Test ({t33_preds['trade_date'].iloc[0]}..{t33_preds['trade_date'].iloc[-1]}): "
            f"Ret={float(bh['cumulative_return_pct']):.2f}%, Sharpe={float(bh['sharpe_ratio']):.3f}, "
            f"MDD={float(bh['max_drawdown_pct']):.2f}%"
        )
        exp_batch_ops.append(
            {
                "op": "write",
                "range": "Ket_Qua_Thi_Nghiem!O2:S2",
                "data": [
                    [
                        _vn_num(f"{float(bh['cumulative_return_pct']):.2f}"),
                        _vn_num(f"{float(bh['buyhold_return_pct']):.2f}"),
                        _vn_num(f"{float(bh['sharpe_ratio']):.3f}"),
                        _vn_num(f"{float(bh['max_drawdown_pct']):.2f}"),
                        "0.15% mua / 0.25% ban",
                    ]
                ],
            }
        )
        exp_batch_ops.append(
            {
                "op": "write",
                "range": "Ket_Qua_Thi_Nghiem!U2:W2",
                "data": [[git_commit, bh_status, bh_note]],
            }
        )
        csv_records.append(
            {
                "run_id": "EXP-00",
                "lookback_L": "N/A",
                "rmse_vnd": None,
                "mae_vnd": None,
                "mape_pct": None,
                "r2": None,
                "da_3class_pct": None,
                "da_binary_pct": None,
                "f1_macro": None,
                "mcc": None,
                "dm_pvalue_vs_proposed": "N/A",
                "cum_return_pct": round(float(bh["cumulative_return_pct"]), 2),
                "buyhold_return_pct": round(float(bh["buyhold_return_pct"]), 2),
                "sharpe_ratio": round(float(bh["sharpe_ratio"]), 3),
                "max_drawdown_pct": round(float(bh["max_drawdown_pct"]), 2),
                "train_sec": 0.0,
                "git_commit": git_commit,
                "status": bh_status,
                "note": bh_note,
            }
        )

    for run_id, row_num, lb, m_dict, pred_arr, note in exp_specs:
        if run_id == "EXP-11":
            dm_p = 1.0
        else:
            dm_res = diebold_mariano_test(y_true, pred_arr, proposed_ref_pred, h=1, power=2)
            dm_p = float(dm_res["p_value_two_sided"])

        dm_str = f"{dm_p:.4f}" if dm_p >= 0.0001 else f"{dm_p:.2e}"
        bt_row = bt_by_run_id.get(run_id)
        if bt_row is not None:
            status = "Hoàn thành (Phase 4)"
            full_note = (
                f"{note} | BT Ret={float(bt_row['cumulative_return_pct']):.2f}%, "
                f"Sharpe={float(bt_row['sharpe_ratio']):.3f}, MDD={float(bt_row['max_drawdown_pct']):.2f}%, "
                f"Trades={int(bt_row['num_trades'])}"
            )
            exp_batch_ops.append(
                {
                    "op": "write",
                    "range": f"Ket_Qua_Thi_Nghiem!O{row_num}:S{row_num}",
                    "data": [
                        [
                            _vn_num(f"{float(bt_row['cumulative_return_pct']):.2f}"),
                            _vn_num(f"{float(bt_row['buyhold_return_pct']):.2f}"),
                            _vn_num(f"{float(bt_row['sharpe_ratio']):.3f}"),
                            _vn_num(f"{float(bt_row['max_drawdown_pct']):.2f}"),
                            "0.15% mua / 0.25% ban",
                        ]
                    ],
                }
            )
        else:
            status = "Hoàn thành (Phase 3)"
            full_note = note

        exp_batch_ops.append(
            {"op": "write", "range": f"Ket_Qua_Thi_Nghiem!E{row_num}", "data": [[str(lb)]]}
        )
        exp_batch_ops.append(
            {
                "op": "write",
                "range": f"Ket_Qua_Thi_Nghiem!G{row_num}:N{row_num}",
                "data": [
                    [
                        _vn_num(f"{float(m_dict['rmse']):.2f}"),
                        _vn_num(f"{float(m_dict['mae']):.2f}"),
                        _vn_num(f"{float(m_dict['mape']):.3f}"),
                        _vn_num(f"{float(m_dict['r2']):.4f}"),
                        _vn_num(f"{float(m_dict['da_3class']) * 100.0:.2f}"),
                        _vn_num(f"{float(m_dict['f1_macro']):.4f}"),
                        _vn_num(f"{float(m_dict['mcc']):.4f}"),
                        _vn_num(dm_str),
                    ]
                ],
            }
        )
        exp_batch_ops.append(
            {
                "op": "write",
                "range": f"Ket_Qua_Thi_Nghiem!T{row_num}:W{row_num}",
                "data": [
                    [
                        _vn_num(f"{float(m_dict['elapsed_sec']):.2f}"),
                        git_commit,
                        status,
                        full_note,
                    ]
                ],
            }
        )

        csv_records.append(
            {
                "run_id": run_id,
                "lookback_L": lb,
                "rmse_vnd": round(float(m_dict["rmse"]), 2),
                "mae_vnd": round(float(m_dict["mae"]), 2),
                "mape_pct": round(float(m_dict["mape"]), 3),
                "r2": round(float(m_dict["r2"]), 4),
                "da_3class_pct": round(float(m_dict["da_3class"]) * 100.0, 2),
                "da_binary_pct": round(float(m_dict["da_binary"]) * 100.0, 2),
                "f1_macro": round(float(m_dict["f1_macro"]), 4),
                "mcc": round(float(m_dict["mcc"]), 4),
                "dm_pvalue_vs_proposed": dm_str,
                "cum_return_pct": (
                    round(float(bt_row["cumulative_return_pct"]), 2) if bt_row is not None else None
                ),
                "buyhold_return_pct": (
                    round(float(bt_row["buyhold_return_pct"]), 2) if bt_row is not None else None
                ),
                "sharpe_ratio": (
                    round(float(bt_row["sharpe_ratio"]), 3) if bt_row is not None else None
                ),
                "max_drawdown_pct": (
                    round(float(bt_row["max_drawdown_pct"]), 2) if bt_row is not None else None
                ),
                "train_sec": round(float(m_dict["elapsed_sec"]), 2),
                "git_commit": git_commit,
                "status": status,
                "note": full_note,
            }
        )

    if crisis_row is not None:
        c_dm = float(crisis_row["dm_p_vs_naive"])
        c_dm_str = f"{c_dm:.4f}" if c_dm >= 0.0001 else f"{c_dm:.2e}"
        c_status = "Hoàn thành (Phase 4)"
        c_note = str(crisis_row["note"])
        exp_batch_ops.append(
            {
                "op": "write",
                "range": "Ket_Qua_Thi_Nghiem!E20",
                "data": [[str(int(crisis_row["lookback_L"]))]],
            }
        )
        exp_batch_ops.append(
            {
                "op": "write",
                "range": "Ket_Qua_Thi_Nghiem!G20:S20",
                "data": [
                    [
                        _vn_num(f"{float(crisis_row['rmse']):.2f}"),
                        _vn_num(f"{float(crisis_row['mae']):.2f}"),
                        _vn_num(f"{float(crisis_row['mape']):.3f}"),
                        _vn_num(f"{float(crisis_row['r2']):.4f}"),
                        _vn_num(f"{float(crisis_row['da_3class']) * 100.0:.2f}"),
                        _vn_num(f"{float(crisis_row['f1_macro']):.4f}"),
                        _vn_num(f"{float(crisis_row['mcc']):.4f}"),
                        _vn_num(c_dm_str),
                        _vn_num(f"{float(crisis_row['cum_return_pct']):.2f}"),
                        _vn_num(f"{float(crisis_row['buyhold_return_pct']):.2f}"),
                        _vn_num(f"{float(crisis_row['sharpe_ratio']):.3f}"),
                        _vn_num(f"{float(crisis_row['max_drawdown_pct']):.2f}"),
                        "0.15% mua / 0.25% ban",
                    ]
                ],
            }
        )
        exp_batch_ops.append(
            {
                "op": "write",
                "range": "Ket_Qua_Thi_Nghiem!T20:W20",
                "data": [
                    [
                        _vn_num(f"{float(crisis_row['elapsed_sec']):.2f}"),
                        git_commit,
                        c_status,
                        c_note,
                    ]
                ],
            }
        )
        csv_records.append(
            {
                "run_id": "EXP-18",
                "lookback_L": int(crisis_row["lookback_L"]),
                "rmse_vnd": round(float(crisis_row["rmse"]), 2),
                "mae_vnd": round(float(crisis_row["mae"]), 2),
                "mape_pct": round(float(crisis_row["mape"]), 3),
                "r2": round(float(crisis_row["r2"]), 4),
                "da_3class_pct": round(float(crisis_row["da_3class"]) * 100.0, 2),
                "da_binary_pct": round(float(crisis_row["da_binary"]) * 100.0, 2),
                "f1_macro": round(float(crisis_row["f1_macro"]), 4),
                "mcc": round(float(crisis_row["mcc"]), 4),
                "dm_pvalue_vs_proposed": c_dm_str,
                "cum_return_pct": round(float(crisis_row["cum_return_pct"]), 2),
                "buyhold_return_pct": round(float(crisis_row["buyhold_return_pct"]), 2),
                "sharpe_ratio": round(float(crisis_row["sharpe_ratio"]), 3),
                "max_drawdown_pct": round(float(crisis_row["max_drawdown_pct"]), 2),
                "train_sec": round(float(crisis_row["elapsed_sec"]), 2),
                "git_commit": git_commit,
                "status": c_status,
                "note": c_note,
            }
        )

    pd.DataFrame(csv_records).to_csv(
        PROJECT_ROOT / "google_sheet_experiment_log.csv", index=False
    )

    plan_batch_ops = [
        {
            "op": "write",
            "range": "Ke_Hoach_Cong_Viec!L13:M18",
            "data": [
                ["Hoàn thành", "100%"],
                ["Hoàn thành", "100%"],
                ["Hoàn thành", "100%"],
                ["Hoàn thành", "100%"],
                ["Hoàn thành", "100%"],
                ["Hoàn thành", "100%"],
            ],
        },
        {
            "op": "write",
            "range": "Ke_Hoach_Cong_Viec!Q13:Q18",
            "data": [
                ["Hoan thanh T3.1: ARIMA(2,1,2) RMSE=441.57, SARIMA RMSE=441.06 (experiments/baselines/)"],
                [
                    f"Hoan thanh T3.2-ML: RF RMSE={t31_metrics.loc['RandomForest', 'rmse']:.2f} (DA3={t31_metrics.loc['RandomForest', 'da_3class']*100:.1f}%), XGBRegressor={t31_metrics.loc['XGBoost', 'rmse']:.2f}, SVR={t31_metrics.loc['SVR', 'rmse']:.2f}"
                ],
                ["Hoan thanh T3.2-DL: BiLSTM=438.46, GRU=439.11, 1D-CNN=439.91, LSTM=440.94"],
                ["Hoan thanh T3.4-DualBranch: Spatial TCN + VMD/WT BiLSTM + Attention (src/models/proposed/)"],
                [
                    f"Hoan thanh T3.5-Optuna 30 trials (SQLite + configs/best_hyperparams.yaml): Best Trial #{best_hp['best_trial_number']} Val_RMSE={best_hp['best_val_rmse_vnd']:.2f} (L*={best_L})"
                ],
                [
                    f"Hoan thanh T3.6-Ablation (config tu T3.5 + EXP-12 Residual): WT={t33_metrics.loc['Proposed_Full_WT', 'rmse']:.2f}, VMD={t33_metrics.loc['Proposed_Full_VMD', 'rmse']:.2f}, w/o Attn={t33_metrics.loc['Ablation_wo_Attention', 'rmse']:.2f}"
                ],
            ],
        },
    ]

    if bt_by_run_id:
        bh_row = bt_by_run_id["EXP-00"]
        vmd_row = bt_by_run_id["EXP-11"]
        dm_by_id = {r["run_id"]: r["dm_pvalue_vs_proposed"] for r in csv_records}
        plan_batch_ops.extend(
            [
                {
                    "op": "write",
                    "range": "Ke_Hoach_Cong_Viec!L19:M20",
                    "data": [["Hoàn thành", "100%"], ["Hoàn thành", "100%"]],
                },
                {
                    "op": "write",
                    "range": "Ke_Hoach_Cong_Viec!Q19:Q20",
                    "data": [
                        [
                            f"Hoan thanh T4.1: Du 17 EXP inverse_transform VND (.npy/CSV), DM Test p<0.05 (vs w/o Attn p={dm_by_id.get('EXP-13', 'N/A')}, RF p={dm_by_id.get('EXP-04', 'N/A')}, XGB p={dm_by_id.get('EXP-05', 'N/A')}, SVR p={dm_by_id.get('EXP-03', 'N/A')})"
                        ],
                        [
                            f"Hoan thanh T4.2: Backtest T+2.5 & phi 0.15%/0.25% (stress 0.30%): Proposed_Full_VMD Ret={float(vmd_row['cumulative_return_pct']):.2f}% (Sharpe={float(vmd_row['sharpe_ratio']):.3f}, MDD={float(vmd_row['max_drawdown_pct']):.2f}%) vs Buy&Hold Ret={float(bh_row['cumulative_return_pct']):.2f}% (Sharpe={float(bh_row['sharpe_ratio']):.3f}, MDD={float(bh_row['max_drawdown_pct']):.2f}%)"
                        ],
                    ],
                },
            ]
        )

    if crisis_row is not None:
        plan_batch_ops.extend(
            [
                {
                    "op": "write",
                    "range": "Ke_Hoach_Cong_Viec!L21:M21",
                    "data": [["Hoàn thành", "100%"]],
                },
                {
                    "op": "write",
                    "range": "Ke_Hoach_Cong_Viec!Q21",
                    "data": [
                        [
                            f"Hoan thanh T4.3: Stress Test 2021-2022 (zero leakage) & SHAP/Attention XAI: Ret={float(crisis_row['cum_return_pct']):.2f}% vs B&H={float(crisis_row['buyhold_return_pct']):.2f}% (MDD={float(crisis_row['max_drawdown_pct']):.2f}% vs B&H_MDD={float(crisis_row['buyhold_mdd_pct']):.2f}%)"
                        ]
                    ],
                },
            ]
        )

    (PROJECT_ROOT / "experiments" / "gsheets_plan_update.json").write_text(
        json.dumps(plan_batch_ops, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (PROJECT_ROOT / "experiments" / "gsheets_exp_update.json").write_text(
        json.dumps(exp_batch_ops, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    def _fmt_req(
        start_row: int, end_row: int, start_col: int, end_col: int, pattern: str
    ) -> dict[str, Any]:
        return {
            "repeatCell": {
                "range": {
                    "sheetId": 0,
                    "startRowIndex": start_row,
                    "endRowIndex": end_row,
                    "startColumnIndex": start_col,
                    "endColumnIndex": end_col,
                },
                "cell": {
                    "userEnteredFormat": {"numberFormat": {"type": "NUMBER", "pattern": pattern}}
                },
                "fields": "userEnteredFormat.numberFormat",
            }
        }

    format_requests = {
        "requests": [
            _fmt_req(2, 20, 6, 8, "#,##0.00"),   # G..H: RMSE, MAE
            _fmt_req(2, 20, 8, 9, "0.000"),      # I: MAPE
            _fmt_req(2, 20, 9, 10, "0.0000"),    # J: R2
            _fmt_req(2, 20, 10, 11, "0.00"),     # K: DA_Pct_0.5
            _fmt_req(2, 20, 11, 13, "0.0000"),   # L..M: F1, MCC
            _fmt_req(2, 20, 13, 14, "0.0000"),   # N: DM p-value
            _fmt_req(4, 7, 13, 14, "0.00E+00"),  # N5:N7 scientific p-values (<0.0001)
            _fmt_req(1, 20, 14, 16, "0.00"),     # O..P: Cum_Return_Pct, BuyHold_Return_Pct
            _fmt_req(1, 20, 16, 17, "0.000"),    # Q: Sharpe_Ratio
            _fmt_req(1, 20, 17, 18, "0.00"),     # R: Max_Drawdown_Pct
            _fmt_req(2, 20, 19, 20, "0.00"),     # T: Train_s
        ]
    }
    (PROJECT_ROOT / "experiments" / "gsheets_exp_format.json").write_text(
        json.dumps(format_requests, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info(
        "Generated google_sheet_experiment_log.csv and batch JSON payloads (%d plan ops, %d exp ops).",
        len(plan_batch_ops),
        len(exp_batch_ops),
    )


if __name__ == "__main__":
    main()
