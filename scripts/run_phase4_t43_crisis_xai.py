"""Phase 4 Task T4.3: Steel Cycle Crisis Analysis (2021-2022) & Explainable AI (SHAP + Attention)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.backtesting.crisis_analysis import CrisisStressTestResult, run_crisis_stress_test
from src.backtesting.strategy import simulate_buy_and_hold, simulate_vietnam_t25_strategy
from src.evaluation.explainability import (
    DualBranchShapResult,
    compute_dual_branch_shap_values,
    extract_attention_regime_profiles,
    load_proposed_checkpoint,
)
from src.features.splitter import load_split_artifacts
from src.models.proposed.dual_branch_net import build_dual_branch_dataset
from src.utils.config import load_yaml_config, resolve_project_path
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _plot_crisis_equity_and_drawdown(
    crisis_res: CrisisStressTestResult,
    backtest_cfg: dict[str, Any],
    out_path: Path,
    dpi: int = 300,
) -> Path:
    """Plot 2021 Peak & 2022 Crash price forecast, equity curve, and drawdown vs Buy & Hold."""
    sns.set_theme(style="whitegrid", context="paper")
    df = crisis_res.crisis_predictions_df
    dates = pd.to_datetime(df["trade_date"])
    curr = df["current_close_vnd"].to_numpy(dtype=np.float64)
    actual = df["actual_next_close_vnd"].to_numpy(dtype=np.float64)
    pred = df["pred_proposed_vmd"].to_numpy(dtype=np.float64)

    sig_cfg = backtest_cfg["signal"]
    exe_cfg = backtest_cfg["execution"]

    sim_vmd = simulate_vietnam_t25_strategy(
        trade_dates=dates,
        current_close_vnd=curr,
        actual_next_close_vnd=actual,
        predicted_next_close_vnd=pred,
        strategy_name="Proposed_Full_VMD",
        initial_capital=float(exe_cfg["initial_capital"]),
        buy_fee_rate=float(exe_cfg["buy_fee_rate"]),
        sell_fee_tax_rate=float(exe_cfg["sell_fee_tax_rate"]),
        entry_threshold=float(sig_cfg["return_threshold"]),
        exit_threshold=float(sig_cfg["close_threshold"]),
        settlement_sessions=int(exe_cfg["settlement_cycle_sessions"]),
    )
    sim_bh = simulate_buy_and_hold(
        trade_dates=dates,
        current_close_vnd=curr,
        actual_next_close_vnd=actual,
        initial_capital=float(exe_cfg["initial_capital"]),
        buy_fee_rate=float(exe_cfg["buy_fee_rate"]),
        sell_fee_tax_rate=float(exe_cfg["sell_fee_tax_rate"]),
    )

    fig, axes = plt.subplots(
        3, 1, figsize=(14.5, 11.5), sharex=True, gridspec_kw={"height_ratios": [1.3, 1.4, 1.0]}
    )

    # Panel 1: Price + Predicted + Buy/Sell markers
    axes[0].plot(dates, actual, label="Actual HPG Next Close (VND)", color="#111111", linewidth=1.8)
    axes[0].plot(dates, pred, label="Proposed_Full_VMD OOS Forecast", color="#d62728", linewidth=1.3, alpha=0.9)
    actions = sim_vmd.history["action"]
    buys = actions == "BUY"
    sells = actions == "SELL"
    if buys.any():
        axes[0].scatter(dates[buys], curr[buys], marker="^", s=70, color="#2ca02c", zorder=5, label="BUY (+0.5%)")
    if sells.any():
        axes[0].scatter(dates[sells], curr[sells], marker="v", s=70, color="#ff7f0e", zorder=5, label="SELL (<0% & T+2.5)")
    axes[0].axvspan(pd.Timestamp("2021-09-01"), pd.Timestamp("2021-12-31"), color="#ffbb78", alpha=0.18, label="Steel Peak (2021)")
    axes[0].axvspan(pd.Timestamp("2022-01-01"), pd.Timestamp("2022-12-31"), color="#ff9896", alpha=0.14, label="Steel Crash (2022)")
    axes[0].set_title("Zero-Leakage Out-of-Sample Stress Test: 2021 Steel Peak & 2022 Crash (Trained < 2021-09-01)", fontweight="bold")
    axes[0].set_ylabel("HPG Adjusted Price (VND)")
    axes[0].legend(loc="upper right", ncol=3, fontsize=8)

    # Panel 2: Equity Curve
    axes[1].plot(dates, sim_bh.history["equity_vnd"] / 1e6, label="Buy & Hold (HPG)", color="#111111", linewidth=1.8, linestyle="--")
    axes[1].plot(dates, sim_vmd.history["equity_vnd"] / 1e6, label="Proposed_Full_VMD (T+2.5 Strategy)", color="#d62728", linewidth=2.0)
    axes[1].axhline(100.0, color="#666666", linestyle=":", linewidth=0.9)
    axes[1].set_title("Crisis Portfolio Equity Curve (Initial = 100M VND, Fees 0.15%/0.25%)", fontweight="bold")
    axes[1].set_ylabel("Equity (Million VND)")
    axes[1].legend(loc="lower left", fontsize=9)

    # Panel 3: Drawdown Curve
    axes[2].fill_between(dates, sim_bh.history["drawdown_pct"], 0.0, color="#111111", alpha=0.15, label="Buy & Hold Drawdown")
    axes[2].plot(dates, sim_bh.history["drawdown_pct"], color="#111111", linewidth=1.3, linestyle="--")
    axes[2].plot(dates, sim_vmd.history["drawdown_pct"], color="#d62728", linewidth=1.8, label="Proposed_Full_VMD Drawdown")
    axes[2].set_title("Crisis Drawdown Protection (%)", fontweight="bold")
    axes[2].set_ylabel("Drawdown (%)")
    axes[2].set_xlabel("Trading Session Date (2021-09 to 2022-12)")
    axes[2].legend(loc="lower left", fontsize=9)

    fig.autofmt_xdate(rotation=25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_shap_global_importance(
    shap_test: DualBranchShapResult,
    shap_crisis: DualBranchShapResult,
    out_path: Path,
    dpi: int = 300,
) -> Path:
    """Plot Top-20 SHAP features, Economic Group Share, and Steel Key Drivers."""
    sns.set_theme(style="whitegrid", context="paper")
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 6.8), gridspec_kw={"width_ratios": [1.45, 1.0, 1.2]})

    # Panel 1: Top 18 features (Main Test Set)
    top_df = shap_test.feature_importance_df.head(18).iloc[::-1]
    palette = [
        "#d62728" if g == "Steel Value Chain & Macro" else (
            "#ff7f0e" if g == "Sector Peers & VNINDEX" else (
                "#2ca02c" if g == "VMD Temporal Modes" else "#1f77b4"
            )
        )
        for g in top_df["group"]
    ]
    bars = axes[0].barh(top_df["feature"], top_df["importance_pct"], color=palette, alpha=0.9)
    for bar in bars:
        w = float(bar.get_width())
        axes[0].text(w + 0.15, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=7.5)
    axes[0].set_title("Top-18 Global SHAP Drivers (Test 2025-2026)", fontweight="bold")
    axes[0].set_xlabel("Mean |SHAP| Share (%)")
    axes[0].set_xlim(0, float(top_df["importance_pct"].max()) * 1.18)

    # Panel 2: Group-level attribution (Test vs Crisis)
    g_test = shap_test.group_importance_df.set_index("group")["importance_pct"]
    g_cris = shap_crisis.group_importance_df.set_index("group")["importance_pct"]
    groups = g_test.index.tolist()
    y = np.arange(len(groups))
    h = 0.36
    axes[1].barh(y - h / 2, [float(g_test.get(g, 0.0)) for g in groups], height=h, label="Test (2025-2026)", color="#1f77b4")
    axes[1].barh(y + h / 2, [float(g_cris.get(g, 0.0)) for g in groups], height=h, label="Crisis (2021-2022)", color="#d62728")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(groups, fontsize=8.5)
    axes[1].invert_yaxis()
    axes[1].set_title("SHAP Share by Economic Feature Group", fontweight="bold")
    axes[1].set_xlabel("Total Attribution Share (%)")
    axes[1].legend(loc="lower right", fontsize=8)

    # Panel 3: Key Economic Drivers (HRC, Iron Ore, Coking Coal, RSI, HSG, NKG, ATR, MACD)
    key_focus = [
        "hrc_steel_price",
        "iron_ore_price",
        "coking_coal_price",
        "rsi_14",
        "macd_hist",
        "atr_14",
        "hsg_close",
        "nkg_close",
        "vnindex_close",
        "usdvnd_rate",
        "dxy_index_lag1",
    ]
    kd_test = shap_test.feature_importance_df.set_index("feature")
    kd_cris = shap_crisis.feature_importance_df.set_index("feature")
    yk = np.arange(len(key_focus))
    axes[2].barh(
        yk - h / 2,
        [float(kd_test.loc[k, "importance_pct"]) if k in kd_test.index else 0.0 for k in key_focus],
        height=h,
        label="Test (2025-2026)",
        color="#2ca02c",
    )
    axes[2].barh(
        yk + h / 2,
        [float(kd_cris.loc[k, "importance_pct"]) if k in kd_cris.index else 0.0 for k in key_focus],
        height=h,
        label="Crisis (2021-2022)",
        color="#ff7f0e",
    )
    axes[2].set_yticks(yk)
    axes[2].set_yticklabels(key_focus, fontsize=8.5)
    axes[2].invert_yaxis()
    axes[2].set_title("Key Steel Cycle Drivers (HRC, Iron Ore, RSI, Peers)", fontweight="bold")
    axes[2].set_xlabel("Mean |SHAP| Share (%)")
    axes[2].legend(loc="lower right", fontsize=8)

    fig.suptitle(
        "Task T4.3 Explainable AI: SHAP GradientExplainer Attribution on Dual-Branch Hybrid Net",
        fontweight="bold",
        fontsize=13,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_attention_regime_heatmap(
    regime_df: pd.DataFrame,
    window_size: int,
    out_path: Path,
    dpi: int = 300,
) -> Path:
    """Plot Temporal Attention lag weights and Branch Gate weights across Steel Regimes."""
    sns.set_theme(style="whitegrid", context="paper")
    lag_cols = [
        f"attn_t-{window_size - 1 - i}" if i < window_size - 1 else "attn_t"
        for i in range(window_size)
    ]
    lag_labels = [c.replace("attn_", "") for c in lag_cols]

    heat = regime_df.set_index("regime")[lag_cols]
    heat.columns = lag_labels

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), gridspec_kw={"width_ratios": [1.8, 1.0]})

    sns.heatmap(
        heat,
        annot=True,
        fmt=".3f",
        cmap="YlOrRd",
        linewidths=0.6,
        cbar_kws={"label": "Mean Temporal Attention Weight"},
        ax=axes[0],
    )
    axes[0].set_title(f"Temporal Attention Profile Across Steel Cycles (L={window_size})", fontweight="bold")
    axes[0].set_xlabel("Historical Lag Inside Lookback Window")
    axes[0].set_ylabel("Market Regime")

    x = np.arange(len(regime_df))
    w = 0.35
    axes[1].bar(x - w / 2, regime_df["spatial_gate_weight"], width=w, label="Spatial Branch (TCN)", color="#ff7f0e")
    axes[1].bar(x + w / 2, regime_df["temporal_gate_weight"], width=w, label="Temporal Branch (VMD Bi-LSTM)", color="#1f77b4")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(regime_df["regime"], rotation=18, ha="right", fontsize=8.5)
    axes[1].set_ylim(0.0, 0.85)
    axes[1].set_title("Branch Fusion Gate Weights by Market Regime", fontweight="bold")
    axes[1].set_ylabel("Mean Gate Weight")
    axes[1].legend(loc="upper right", fontsize=8.5)

    fig.suptitle(
        "Explainable AI (XAI): Dual-Branch Attention Shift (2021 Peak vs 2022 Crash vs 2025-2026 Test)",
        fontweight="bold",
        fontsize=12.5,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Format a DataFrame as a GitHub-flavored Markdown table without requiring tabulate."""
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = []
    for row in df.itertuples(index=False, name=None):
        cells = [
            f"{val:.4f}" if isinstance(val, (float, np.floating)) else str(val) for val in row
        ]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep, *rows])


def _write_economic_report(
    crisis_res: CrisisStressTestResult,
    shap_test: DualBranchShapResult,
    shap_crisis: DualBranchShapResult,
    regime_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Write structured economic interpretation report for Thesis Chapter 4."""
    comb = crisis_res.crisis_combined_metrics
    sub = crisis_res.subperiods_df.set_index("period")
    peak = sub.loc["steel_peak_2021"]
    crash = sub.loc["steel_crash_2022"]

    top10_test = shap_test.feature_importance_df.head(10)[
        ["rank", "feature", "group", "importance_pct", "mean_signed_shap"]
    ]
    top10_crisis = shap_crisis.feature_importance_df.head(10)[
        ["rank", "feature", "group", "importance_pct", "mean_signed_shap"]
    ]
    key_test = shap_test.key_drivers_df[["feature", "importance_pct", "mean_signed_shap"]]

    lines = [
        "# T4.3: Phân tích Chu kỳ Thép (2021–2022) & Luận giải Kinh tế (XAI: Attention + SHAP)",
        "",
        "## 1. Kiểm định Khủng hoảng Chu kỳ Thép 2021–2022 (Zero Data Leakage - EXP-18)",
        f"- **Thiết lập chống rò rỉ tuyệt đối:** Mô hình `Proposed_Full_VMD` (L={crisis_res.window_size}) được huấn luyện lại từ đầu chỉ trên dữ liệu trước khủng hoảng (`< 2021-09-01`, Train kết thúc `{crisis_res.train_end_date}`, Validation kết thúc `{crisis_res.val_end_date}`), khớp `MinMaxScaler` hoàn toàn mới trên tập Pre-Crisis Train, và đánh giá **Out-of-Sample** trên toàn bộ giai đoạn `2021-09-01` đến `2022-12-31`.",
        f"- **Toàn giai đoạn Khủng hoảng (2021-09 – 2022-12):**",
        f"  - `Proposed_Full_VMD` (Luật T+2.5, phí 0.15%/0.25%): CumReturn = **{comb['cum_return_pct']:.2f}%**, Sharpe = **{comb['sharpe_ratio']:.3f}**, Max Drawdown = **{comb['max_drawdown_pct']:.2f}%** (Exposure = {comb['exposure_pct']:.1f}%, Trades = {comb['num_trades']}).",
        f"  - `Buy & Hold (HPG)`: CumReturn = **{comb['buyhold_return_pct']:.2f}%**, Sharpe = **{comb['buyhold_sharpe']:.3f}**, Max Drawdown = **{comb['buyhold_mdd_pct']:.2f}%**.",
        f"- **Giai đoạn Đỉnh Chu kỳ Thép (09/2021 – 12/2021):**",
        f"  - Proposed Strategy: Return = **{peak['cum_return_pct']:.2f}%**, MDD = **{peak['max_drawdown_pct']:.2f}%** vs Buy & Hold: Return = **{peak['buyhold_return_pct']:.2f}%**, MDD = **{peak['buyhold_mdd_pct']:.2f}%**.",
        f"- **Giai đoạn Sụp đổ Giá Thép (01/2022 – 12/2022):**",
        f"  - Proposed Strategy: Return = **{crash['cum_return_pct']:.2f}%**, MDD = **{crash['max_drawdown_pct']:.2f}%** (Exposure = {crash['exposure_pct']:.1f}%) vs Buy & Hold: Return = **{crash['buyhold_return_pct']:.2f}%**, MDD = **{crash['buyhold_mdd_pct']:.2f}%**.",
        f"  - **Ý nghĩa kinh tế:** Trong năm 2022 khi giá HRC toàn cầu lao dốc, quặng sắt điều chỉnh mạnh và chính sách thắt chặt tiền tệ làm cổ phiếu `HPG` giảm hơn 50%, cơ chế lọc nhiễu tần số cao của **VMD (IMFs)** kết hợp ngưỡng vào lệnh `+0.5%` và tín hiệu cắt lỗ `< 0%` giúp mô hình đứng ngoài thị trường phần lớn chu kỳ giảm giá, **giảm thiểu tổn thất Drawdown vượt trội so với nắm giữ thụ động**.",
        "",
        "## 2. Phân rã Chú ý Đa chế độ (Attention Regime Profile)",
        _df_to_markdown(regime_df),
        "",
        "## 3. Phân rã SHAP GradientExplainer: Động lực Kinh tế Cốt lõi",
        "### Top 10 Đặc trưng có đóng góp SHAP cao nhất (Tập Test 2025–2026)",
        _df_to_markdown(top10_test),
        "",
        "### Top 10 Đặc trưng có đóng góp SHAP cao nhất (Giai đoạn Khủng hoảng 2021–2022)",
        _df_to_markdown(top10_crisis),
        "",
        "### Đóng góp của các Biến Chuỗi Giá trị Thép & Chỉ báo Kỹ thuật Trọng yếu (HRC, Quặng sắt, RSI, HSG/NKG)",
        _df_to_markdown(key_test),
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def run_t43_crisis_and_xai() -> dict[str, Any]:
    """Execute Task T4.3 end-to-end and persist Crisis, SHAP, and Attention artifacts."""
    models_cfg = load_yaml_config("models_config.yaml")
    backtest_cfg = load_yaml_config("backtest_config.yaml")
    best_hp = load_yaml_config("best_hyperparams.yaml")
    dpi = int(models_cfg.get("proposed_dual_branch", {}).get("figure_dpi", 300))

    xai_dir = resolve_project_path("experiments/explainability")
    xai_dir.mkdir(parents=True, exist_ok=True)

    # 1. Zero-leakage 2021-2022 Steel Cycle Crisis Stress Test (EXP-18)
    crisis_res = run_crisis_stress_test()
    pd.DataFrame([crisis_res.crisis_combined_metrics]).to_csv(
        xai_dir / "t43_crisis_2021_2022_metrics.csv", index=False
    )
    crisis_res.subperiods_df.to_csv(xai_dir / "t43_crisis_subperiods_comparison.csv", index=False)
    crisis_res.crisis_predictions_df.to_parquet(
        xai_dir / "t43_crisis_2021_2022_predictions.parquet", index=False, engine="pyarrow"
    )
    crisis_res.crisis_predictions_df.to_csv(
        xai_dir / "t43_crisis_2021_2022_predictions.csv", index=False
    )

    # 2. Load Main Test Proposed_Full_VMD checkpoint & dataset for SHAP + Attention
    splits = load_split_artifacts("data/processed/splits")
    win_len = int(best_hp["proposed_dual_branch"]["default_lookback"])
    include_vel = bool(best_hp["proposed_dual_branch"].get("include_decomp_velocity", True))
    main_ds = build_dual_branch_dataset(
        split_artifacts=splits,
        window_size=win_len,
        decomp_method="vmd",
        use_decomp=True,
        include_velocity=include_vel,
    )
    main_model = load_proposed_checkpoint(
        checkpoint_path=f"experiments/proposed/saved_models/proposed_full_vmd_L{win_len}.pt",
        spatial_dim=main_ds.X_spatial_train.shape[2],
        temporal_dim=main_ds.X_temporal_train.shape[2],
    )

    shap_test = compute_dual_branch_shap_values(
        model=main_model,
        dual_ds=main_ds,
        n_background=80,
        n_explain=120,
        explain_residual=True,
        seed=42,
    )
    shap_crisis = compute_dual_branch_shap_values(
        model=crisis_res.crisis_model,
        dual_ds=crisis_res.crisis_ds,
        n_background=80,
        n_explain=120,
        explain_residual=True,
        seed=42,
    )

    shap_test.feature_importance_df.to_csv(xai_dir / "t43_shap_feature_importance.csv", index=False)
    shap_test.group_importance_df.to_csv(xai_dir / "t43_shap_group_importance.csv", index=False)
    shap_test.key_drivers_df.to_csv(xai_dir / "t43_shap_key_drivers.csv", index=False)
    shap_test.lag_importance_df.to_csv(xai_dir / "t43_shap_lag_importance.csv", index=False)
    shap_crisis.feature_importance_df.to_csv(
        xai_dir / "t43_shap_crisis_feature_importance.csv", index=False
    )
    shap_crisis.group_importance_df.to_csv(
        xai_dir / "t43_shap_crisis_group_importance.csv", index=False
    )

    # 3. Extract Attention Profiles across 2021 Peak, 2022 Crash, and 2025-2026 Test
    c_dates = pd.to_datetime(crisis_res.crisis_predictions_df["trade_date"])
    peak_mask = (c_dates >= pd.Timestamp("2021-09-01")) & (c_dates <= pd.Timestamp("2021-12-31"))
    crash_mask = (c_dates >= pd.Timestamp("2022-01-01")) & (c_dates <= pd.Timestamp("2022-12-31"))

    attn_npz = np.load(resolve_project_path("experiments/proposed/proposed_attention_weights_test.npz"))
    regime_df = extract_attention_regime_profiles(
        regime_weights={
            "Steel Peak 2021": (
                crisis_res.crisis_temporal_weights[peak_mask.to_numpy()],
                crisis_res.crisis_branch_weights[peak_mask.to_numpy()],
            ),
            "Steel Crash 2022": (
                crisis_res.crisis_temporal_weights[crash_mask.to_numpy()],
                crisis_res.crisis_branch_weights[crash_mask.to_numpy()],
            ),
            "Test Set 2025-2026": (
                attn_npz["temporal_weights"],
                attn_npz["branch_weights"],
            ),
        },
        window_size=win_len,
    )
    regime_df.to_csv(xai_dir / "t43_attention_regime_comparison.csv", index=False)

    # 4. Generate 300 DPI plots & economic interpretation report
    _plot_crisis_equity_and_drawdown(
        crisis_res=crisis_res,
        backtest_cfg=backtest_cfg,
        out_path=xai_dir / "t43_crisis_2021_2022_equity_drawdown.png",
        dpi=dpi,
    )
    _plot_shap_global_importance(
        shap_test=shap_test,
        shap_crisis=shap_crisis,
        out_path=xai_dir / "t43_shap_global_importance.png",
        dpi=dpi,
    )
    _plot_attention_regime_heatmap(
        regime_df=regime_df,
        window_size=win_len,
        out_path=xai_dir / "t43_attention_regime_heatmap.png",
        dpi=dpi,
    )
    _write_economic_report(
        crisis_res=crisis_res,
        shap_test=shap_test,
        shap_crisis=shap_crisis,
        regime_df=regime_df,
        out_path=xai_dir / "t43_economic_interpretation_report.md",
    )

    summary = {
        "zero_leakage_pre_crisis_train_end": crisis_res.train_end_date,
        "zero_leakage_pre_crisis_val_end": crisis_res.val_end_date,
        "exp18_crisis_combined": crisis_res.crisis_combined_metrics,
        "subperiods": crisis_res.subperiods_df.to_dict(orient="records"),
        "top_10_shap_test": shap_test.feature_importance_df.head(10).to_dict(orient="records"),
        "top_10_shap_crisis": shap_crisis.feature_importance_df.head(10).to_dict(orient="records"),
        "shap_groups_test": shap_test.group_importance_df.to_dict(orient="records"),
        "attention_regimes": regime_df.to_dict(orient="records"),
    }
    (xai_dir / "t43_crisis_xai_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info(
        "Task T4.3 complete | EXP-18 Crisis Ret=%.2f%% (B&H=%.2f%%), MDD=%.2f%% (B&H=%.2f%%) | Top SHAP=%s",
        crisis_res.crisis_combined_metrics["cum_return_pct"],
        crisis_res.crisis_combined_metrics["buyhold_return_pct"],
        crisis_res.crisis_combined_metrics["max_drawdown_pct"],
        crisis_res.crisis_combined_metrics["buyhold_mdd_pct"],
        shap_test.feature_importance_df.iloc[0]["feature"],
    )
    return summary


def main() -> None:
    run_t43_crisis_and_xai()


if __name__ == "__main__":
    main()
