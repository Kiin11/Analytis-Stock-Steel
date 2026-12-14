# Hướng dẫn Chạy Pipeline — Analytis Stock Steel (HPG)

Tài liệu hướng dẫn cài đặt môi trường và chạy tuần tự toàn bộ 4 giai đoạn chính cùng giai đoạn mở rộng Forward Test H2/2026 của hệ thống dự báo giá cổ phiếu thép **HPG** (ETL & PostgreSQL → Tiền xử lý & Phân rã WT/VMD → Huấn luyện Mô hình → Đánh giá, Backtest T+2.5 & XAI → Forward Test thực chiến 100 triệu VND trên HOSE).

---

## 1. Chuẩn bị môi trường

### Yêu cầu hệ thống
- **Python**: khuyến nghị **3.11 – 3.12** (tương thích tốt nhất với `torch`, `optuna`, `shap`, `xgboost`).
- **PostgreSQL 14+** (Local hoặc Azure Database for PostgreSQL).
- **Dữ liệu đầu vào**: các file Excel lịch sử giá HPG từ CafeF (`2018` – `2026-06-30`) nằm sẵn tại `data/import/`.

### 1.1. Tạo môi trường ảo & cài đặt thư viện

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **Lưu ý:**
> - Nếu PowerShell báo lỗi chặn chạy `Activate.ps1`, chạy một lần lệnh:
>   `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`
> - `xgboost` là **bắt buộc** cho baseline `EXP-05` (`XGBRegressor`) và `EXP-12` (Residual Booster); cơ chế fallback sang `GradientBoostingRegressor` đã được tắt để đảm bảo tính nhất quán thực nghiệm.

**macOS / Linux (bash/zsh):**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 1.2. Cấu hình kết nối PostgreSQL (`.env`)

Sao chép file mẫu `.env.example` thành `.env` và điền thông tin server PostgreSQL của bạn:

```powershell
Copy-Item .env.example .env
```

Các biến cần cấu hình trong `.env`:
```env
DATABASE_URL=postgresql+psycopg2://<USER>:<PASSWORD>@<HOST>:5432/hpg_thesis_dw?sslmode=require
PGHOST=<HOST>
PGPORT=5432
PGUSER=<USER>
PGPASSWORD=<PASSWORD>
PGDATABASE=hpg_thesis_dw
PGSSLMODE=require
```

> **Lưu ý:** Khi chạy bước `T1.1`, hệ thống sẽ tự động kiểm tra và tạo database đích (ví dụ `hpg_thesis_dw`) nếu chưa tồn tại trên server PostgreSQL (tài khoản kết nối cần có quyền `CREATEDB`).

---

## 2. Giai đoạn 1 — ETL & PostgreSQL Data Warehouse

Chạy tuần tự các tác vụ từ `T1.1` đến `T1.5` (khung dữ liệu lịch sử `2018-01-01` → `2026-06-30`):

```powershell
python scripts/run_phase1_t11_init_schema.py
python scripts/run_phase1_t12_fetch_equities.py
python scripts/run_phase1_t13_fetch_macro.py
python scripts/run_phase1_t14_load_postgres.py
python scripts/run_phase1_t15_export_master.py
```

| Bước | Script | Chức năng & Đầu ra chính |
| :--- | :--- | :--- |
| **T1.1** | `run_phase1_t11_init_schema.py` | Tự tạo database nếu chưa có & chạy `sql/01_init_schema.sql` (tạo bảng, index, trigger). Hỗ trợ `--db-config`. |
| **T1.2** | `run_phase1_t12_fetch_equities.py` | Thu thập giá cổ phiếu `HPG`, `HSG`, `NKG`, `VNINDEX` vào `data/raw/`. |
| **T1.3** | `run_phase1_t13_fetch_macro.py` | Thu thập biến vĩ mô & hàng hóa thép (`IRON_ORE`, `COKING_COAL`, `HRC_STEEL`, `USDVND`, `DXY`) vào `data/raw/`. |
| **T1.4** | `run_phase1_t14_load_postgres.py` | Upsert idempotent dữ liệu CSV vào PostgreSQL (`market_equity_daily`, `global_macro_daily`, `etl_ingestion_log`). |
| **T1.5** | `run_phase1_t15_export_master.py` | Triển khai Master View (`sql/02_create_master_view.sql`) & xuất `data/processed/master_dataset.parquet`, `reports/metrics/phase1_data_audit.json`. |

**Kiểm thử Giai đoạn 1:**
```powershell
pytest tests/test-etl.py -v
```

---

## 3. Giai đoạn 2 — Kỹ thuật Đặc trưng, Kiểm định Dừng & Phân rã WT/VMD

```powershell
python scripts/run_phase2_t21_features.py
python scripts/run_phase2_t22_stationarity.py
python scripts/run_phase2_t23_splitter.py
python scripts/run_phase2_t24_decomposition.py
```

| Bước | Script | Chức năng & Đầu ra chính |
| :--- | :--- | :--- |
| **T2.1** | `run_phase2_t21_features.py` | Tính 42 đặc trưng gồm chỉ báo kỹ thuật (RSI-14, Stochastic, MACD, EMA 10/20/50, SMA 20/60, Bollinger Bands, ATR-14, OBV), biến vĩ mô & log-return → `data/processed/features.parquet`. |
| **T2.2** | `run_phase2_t22_stationarity.py` | Thống kê mô tả, kiểm định ADF & biểu đồ ACF/PACF → `experiments/stationarity/`. |
| **T2.3** | `run_phase2_t23_splitter.py` | Chia tập theo thời gian 70/15/15 & fit `MinMaxScaler` chỉ trên tập Train → `data/processed/splits/` (`scaler_X.joblib`, `scaler_y.joblib`, `split_metadata.json`, các file Parquet raw/scaled). |
| **T2.4** | `run_phase2_t24_decomposition.py` | Phân rã chuỗi cửa sổ trượt nhân quả (causal sliding-window) WT (`db4`, level 2) & VMD (`K=4`) cho `L ∈ {10, 20, 60}` → `data/decomposed/`, `experiments/decomposition/`. |

**Kiểm thử Giai đoạn 2 (bắt buộc pass chống rò rỉ dữ liệu trước khi train GĐ 3):**
```powershell
pytest tests/test_features.py tests/test_no_leakage.py -v
```

---

## 4. Giai đoạn 3 — Huấn luyện Mô hình & Ablation Study

```powershell
python scripts/run_phase3_baselines.py
python scripts/run_phase3_dl_single.py
python scripts/run_phase3_proposed.py
```

| Bước | Script | Chức năng & Đầu ra chính |
| :--- | :--- | :--- |
| **T3.1** | `run_phase3_baselines.py` | Huấn luyện `Naive_RW`, `ARIMA`, `SARIMA`, `SVR`, `RandomForest`, `XGBoost` (`XGBRegressor`, `L ∈ {10, 20, 60}`) → `experiments/baselines/`. Hỗ trợ `--models-config`, `--features-config`. |
| **T3.2** | `run_phase3_dl_single.py` | Huấn luyện các mô hình Deep Learning đơn lẻ (`LSTM`, `BiLSTM`, `GRU`, `1D-CNN`, `L ∈ {10, 20, 60}`) → `experiments/baselines/`. Hỗ trợ `--models-config`, `--features-config`. |
| **T3.5–T3.6** | `run_phase3_proposed.py` | Tối ưu siêu tham số Optuna (mặc định 30 trials → `configs/best_hyperparams.yaml`, tìm `L* = 10`), huấn luyện mô hình Dual-Branch đề xuất (`Proposed_Full_VMD` / `Proposed_Full_WT`), Ablation Study (`w/o Attention`, `w/o Spatial`, `w/o Decomposition`), Residual Booster (`EXP-12`) & kiểm định độ nhạy cửa sổ `L ∈ {10, 20, 60}` (`EXP-11/16/17`) → `experiments/proposed/`. |

**Các tham số tùy chọn hữu ích cho `run_phase3_proposed.py`:**
```powershell
# Tùy chỉnh số trial Optuna
python scripts/run_phase3_proposed.py --n-trials 50

# Bỏ qua Optuna, dùng trực tiếp siêu tham số đã lưu trong configs/best_hyperparams.yaml
python scripts/run_phase3_proposed.py --skip-optuna
```

**Kiểm thử Giai đoạn 3:**
```powershell
pytest tests/test_baselines_t31.py tests/test_dl_single_t32.py tests/test_proposed_t33.py -v
```

---

## 5. Giai đoạn 4 — Đánh giá, Backtest T+2.5, Khủng hoảng & XAI

```powershell
python scripts/run_phase4_t41_evaluation.py
python scripts/run_phase4_t42_backtest.py
python scripts/run_phase4_t43_crisis_xai.py
python scripts/sync_google_sheets.py
```

| Bước | Script | Chức năng & Đầu ra chính |
| :--- | :--- | :--- |
| **T4.1** | `run_phase4_t41_evaluation.py` | Đánh giá hồi quy (RMSE, MAE, MAPE, R² trên thang VND), phân loại xu hướng ±0.5% (DA, F1, MCC), kiểm định Pesaran-Timmermann & Diebold-Mariano (ma trận cặp + heatmap) → `experiments/evaluation/` (kèm `predictions_npy/`). |
| **T4.2** | `run_phase4_t42_backtest.py` | Mô phỏng chiến lược giao dịch thị trường Việt Nam (chu kỳ **T+2.5**, phí chuẩn mua 0.15% / bán 0.25%, kiểm định độ nhạy phí 0.15%/0.15% và 0.30%/0.30%, vốn 100 triệu VND) → `experiments/backtesting/`. |
| **T4.3** | `run_phase4_t43_crisis_xai.py` | Stress test chu kỳ khủng hoảng thép 2021–2022 (`EXP-18`, zero leakage), giải thích mô hình bằng SHAP (`GradientExplainer`) + Attention regime weights & xuất báo cáo kinh tế (`t43_economic_interpretation_report.md`) → `experiments/explainability/`. |
| **Sync** | `sync_google_sheets.py` | Tổng hợp toàn bộ kết quả thực nghiệm (`EXP-00`..`EXP-18`) ra `google_sheet_experiment_log.csv` và payload JSON (`experiments/gsheets_*.json`). |

**Kiểm thử Giai đoạn 4:**
```powershell
pytest tests/test_evaluation_t41.py tests/test_backtest.py tests/test_explainability_crisis_t43.py -v
```

---

## 6. Giai đoạn Mở rộng — Forward Test H2/2026 (Mô phỏng 100 triệu VND trên HOSE)

Kiểm định ngoài mẫu nghiêm ngặt (strict Out-of-Sample) trên dữ liệu thực tế nửa cuối năm 2026 (`2026-07-01` → `2026-12-01`) bằng trọng số mô hình đóng băng từ Giai đoạn 3 (`experiments/proposed/saved_models/proposed_full_vmd_L10.pt`) và bộ mô phỏng khớp lệnh thực tế HOSE (`src/backtesting/live_sim_100m.py`).

> **Điều kiện tiên quyết:** Đã hoàn thành Giai đoạn 1 (`data/processed/master_dataset.parquet`), Giai đoạn 2 (`data/processed/splits/scaler_*.joblib`, `split_metadata.json`) và Giai đoạn 3 (`experiments/proposed/saved_models/proposed_full_vmd_L10.pt`). Cần kết nối internet để tải dữ liệu H2/2026 ở bước `Extend-1`.

```powershell
python scripts/run_extend1_forward_data.py
python scripts/run_extend2_forward_sim.py
python scripts/run_extend3_forward_analysis.py
```

| Bước | Script | Chức năng & Đầu ra chính |
| :--- | :--- | :--- |
| **Extend-1** | `run_extend1_forward_data.py` | Thu thập & đồng bộ nhân quả dữ liệu thực tế H2/2026 (`2026-06-01` → `2026-12-01`, dùng tháng 6 làm buffer `L*=10`) từ VNDIRECT (`HPG`, `HSG`, `NKG`, `VNINDEX`), Yahoo Finance (`IRON_ORE`, `HRC_STEEL`, `USDVND`, `DXY` trễ 1 ngày) & Sina Futures (`COKING_COAL`); nối tiếp với `master_dataset.parquet` để tính liên tục 42 đặc trưng → `data/forward_test_h2_2026.parquet`. |
| **Extend-2** | `run_extend2_forward_sim.py` | Suy luận nhân quả bằng `proposed_full_vmd_L10.pt` + scaler đóng băng của tập Train và mô phỏng danh mục **100 triệu VND** trên HOSE (lô chẵn 100 cp, mua ATO / bán ATC, kiểm tra khóa trần/sàn ±7%, cổ phiếu T+2.5, tiền về T+2, phí VPS 0.15% + sở HOSE 0.027% + thuế bán 0.10% + lưu ký VSDC 0.27 VND/cp/tháng + phí hệ thống VPS 27,500 VND/tháng) đối chiếu với Buy & Hold → `experiments/forward_test_100m_tradelog.csv`, `experiments/forward_test_100m_daily_nav.csv`, `experiments/forward_test_100m_bh_tradelog.csv`. |
| **Extend-3** | `run_extend3_forward_analysis.py` | Tổng hợp bảng chỉ số hiệu suất (Ending NAV, Net Return, Alpha vs B&H, Sharpe, Max Drawdown, tổng phí/thuế, tỷ lệ tiền nhàn rỗi) và phân rã theo tháng so với Buy & Hold HPG & VN-Index → `experiments/forward_test_100m_summary.csv`, `experiments/forward_test_100m_monthly.csv`, biểu đồ 300 DPI (`figures/fig4_9_forward_test_100m_nav.png`, `figures/fig4_10_forward_test_hpg_signals.png`). |

**Kiểm thử Giai đoạn Mở rộng & toàn bộ hệ thống:**
```powershell
# Kiểm thử riêng bộ mô phỏng HOSE 100M VND
pytest tests/test_live_sim_100m.py -v

# Chạy toàn bộ test suite
pytest tests/ -v
```

---

## 7. Xử lý lỗi thường gặp

| Lỗi | Nguyên nhân & Cách khắc phục |
| :--- | :--- |
| `FATAL: database "hpg_thesis_dw" does not exist` | Chạy lại `python scripts/run_phase1_t11_init_schema.py` (đã tích hợp tự động tạo DB). Nếu vẫn lỗi, kiểm tra tài khoản trong `.env` có quyền `CREATEDB` hoặc tạo tay `CREATE DATABASE hpg_thesis_dw;` trên Azure/PostgreSQL. |
| `could not connect to server` / timeout | Kiểm tra firewall rule (whitelist IP hiện tại trên Azure PostgreSQL) và `sslmode=require` trong `.env`. |
| `ModuleNotFoundError: No module named 'torch' / 'optuna' / 'shap'` hoặc `ImportError: xgboost is required` | Cài bổ sung bằng `pip install torch optuna shap xgboost`. Nếu dùng Python quá mới chưa có wheel cho PyTorch/XGBoost, chuyển sang Python 3.11 hoặc 3.12. |
| `master_dataset.parquet must be generated` khi chạy `pytest tests/test-etl.py` | Chạy xong bước `T1.5` (`run_phase1_t15_export_master.py`) trước khi chạy test Giai đoạn 1. |
| Thiếu file `proposed_full_vmd_L10.pt` khi chạy `run_extend2_forward_sim.py` | Cần chạy xong `run_phase3_proposed.py` để sinh checkpoint mô hình đóng băng trong `experiments/proposed/saved_models/`. |
| Lỗi kết nối API ở `run_extend1_forward_data.py` | Kiểm tra kết nối internet tới VNDIRECT, Yahoo Finance và Sina Futures; thử chạy lại nếu API bị giới hạn tạm thời (rate limit). |
