# Hướng dẫn Chạy Pipeline — Analytis Stock Steel (HPG)

Tài liệu hướng dẫn cài đặt môi trường và chạy tuần tự toàn bộ 4 giai đoạn của hệ thống dự báo giá cổ phiếu thép **HPG** (ETL & PostgreSQL → Tiền xử lý & Phân rã WT/VMD → Huấn luyện Mô hình → Đánh giá, Backtest T+2.5 & XAI).

---

## 1. Chuẩn bị môi trường

### Yêu cầu hệ thống
- **Python**: khuyến nghị **3.11 – 3.12** (tương thích tốt nhất với `torch`, `optuna`, `shap`, `xgboost`).
- **PostgreSQL 14+** (Local hoặc Azure Database for PostgreSQL).
- **Dữ liệu đầu vào**: các file Excel lịch sử giá HPG từ CafeF nằm sẵn tại `data/import/`.

### 1.1. Tạo môi trường ảo & cài đặt thư viện

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install torch optuna shap xgboost
```

> **Lưu ý:**
> - Nếu PowerShell báo lỗi chặn chạy `Activate.ps1`, chạy một lần lệnh:
>   `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`
> - `xgboost` là tùy chọn (nếu không cài, pipeline tự động fallback sang `GradientBoostingRegressor` của `scikit-learn`).

**macOS / Linux (bash/zsh):**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install torch optuna shap xgboost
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

Chạy tuần tự các tác vụ từ `T1.1` đến `T1.5`:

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
| **T2.1** | `run_phase2_t21_features.py` | Tính chỉ báo kỹ thuật (RSI, Stochastic, MACD, EMA/SMA, Bollinger Bands, ATR, OBV) & log-return → `data/processed/features.parquet`. |
| **T2.2** | `run_phase2_t22_stationarity.py` | Thống kê mô tả, kiểm định ADF & biểu đồ ACF/PACF → `experiments/stationarity/`. |
| **T2.3** | `run_phase2_t23_splitter.py` | Chia tập theo thời gian 70/15/15 & fit MinMaxScaler chỉ trên tập Train → `data/processed/splits/`. |
| **T2.4** | `run_phase2_t24_decomposition.py` | Phân rã chuỗi cửa sổ trượt nhân quả (causal sliding-window) WT (`db4`) & VMD (`K=4`) → `data/decomposed/`, `experiments/decomposition/`. |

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
| **T3.1** | `run_phase3_baselines.py` | Huấn luyện ARIMA, SARIMA, SVR, RandomForest, XGBoost/GBR → `experiments/baselines/`. |
| **T3.2** | `run_phase3_dl_single.py` | Huấn luyện các mô hình Deep Learning đơn lẻ (LSTM, BiLSTM, GRU, 1D-CNN) → `experiments/baselines/`. |
| **T3.5–T3.6** | `run_phase3_proposed.py` | Tối ưu siêu tham số Optuna (mặc định 30 trials → `configs/best_hyperparams.yaml`), chạy mô hình Dual-Branch đề xuất (VMD/WT), Ablation Study & Residual Booster → `experiments/proposed/`. |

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
| **T4.1** | `run_phase4_t41_evaluation.py` | Đánh giá hồi quy (RMSE, MAE, MAPE, R² trên thang VND), phân loại xu hướng ±0.5% (DA, F1, MCC) & kiểm định Diebold-Mariano. |
| **T4.2** | `run_phase4_t42_backtest.py` | Mô phỏng chiến lược giao dịch thị trường Việt Nam (chu kỳ **T+2.5**, phí mua 0.15%, phí+thuế bán 0.25%, vốn 100 triệu VND) → `experiments/backtesting/`. |
| **T4.3** | `run_phase4_t43_crisis_xai.py` | Stress test chu kỳ khủng hoảng thép 2021–2022 (zero leakage) & giải thích mô hình bằng SHAP + Attention weights → `experiments/explainability/`. |
| **Sync** | `sync_google_sheets.py` | Tổng hợp toàn bộ kết quả thực nghiệm (`EXP-00`..`EXP-18`) ra `google_sheet_experiment_log.csv` và payload JSON (`experiments/gsheets_*.json`). |

**Kiểm thử Giai đoạn 4 & toàn bộ hệ thống:**
```powershell
# Kiểm thử riêng Giai đoạn 4
pytest tests/test_evaluation_t41.py tests/test_backtest.py tests/test_explainability_crisis_t43.py -v

# Chạy toàn bộ test suite
pytest tests/ -v
```

---

## 6. Xử lý lỗi thường gặp

| Lỗi | Nguyên nhân & Cách khắc phục |
| :--- | :--- |
| `FATAL: database "hpg_thesis_dw" does not exist` | Chạy lại `python scripts/run_phase1_t11_init_schema.py` (đã tích hợp tự động tạo DB). Nếu vẫn lỗi, kiểm tra tài khoản trong `.env` có quyền `CREATEDB` hoặc tạo tay `CREATE DATABASE hpg_thesis_dw;` trên Azure/PostgreSQL. |
| `could not connect to server` / timeout | Kiểm tra firewall rule (whitelist IP hiện tại trên Azure PostgreSQL) và `sslmode=require` trong `.env`. |
| `ModuleNotFoundError: No module named 'torch' / 'optuna' / 'shap'` | Cài bổ sung bằng `pip install torch optuna shap xgboost`. Nếu dùng Python quá mới chưa có wheel cho PyTorch, chuyển sang Python 3.11 hoặc 3.12. |
| `master_dataset.parquet must be generated` khi chạy `pytest tests/test-etl.py` | Chạy xong bước `T1.5` (`run_phase1_t15_export_master.py`) trước khi chạy test Giai đoạn 1. |
