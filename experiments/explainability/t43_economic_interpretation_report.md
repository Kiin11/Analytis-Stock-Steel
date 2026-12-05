# T4.3: Phân tích Chu kỳ Thép (2021–2022) & Luận giải Kinh tế (XAI: Attention + SHAP)

## 1. Kiểm định Khủng hoảng Chu kỳ Thép 2021–2022 (Zero Data Leakage - EXP-18)
- **Thiết lập chống rò rỉ tuyệt đối:** Mô hình `Proposed_Full_VMD` (L=10) được huấn luyện lại từ đầu chỉ trên dữ liệu trước khủng hoảng (`< 2021-09-01`, Train kết thúc `2021-02-26`, Validation kết thúc `2021-08-31`), khớp `MinMaxScaler` hoàn toàn mới trên tập Pre-Crisis Train, và đánh giá **Out-of-Sample** trên toàn bộ giai đoạn `2021-09-01` đến `2022-12-31`.
- **Toàn giai đoạn Khủng hoảng (2021-09 – 2022-12):**
  - `Proposed_Full_VMD` (Luật T+2.5, phí 0.15%/0.25%): CumReturn = **23.10%**, Sharpe = **1.239**, Max Drawdown = **-1.23%** (Exposure = 2.1%, Trades = 2).
  - `Buy & Hold (HPG)`: CumReturn = **-48.50%**, Sharpe = **-1.019**, Max Drawdown = **-72.45%**.
- **Giai đoạn Đỉnh Chu kỳ Thép (09/2021 – 12/2021):**
  - Proposed Strategy: Return = **0.00%**, MDD = **0.00%** vs Buy & Hold: Return = **-5.34%**, MDD = **-22.50%**.
- **Giai đoạn Sụp đổ Giá Thép (01/2022 – 12/2022):**
  - Proposed Strategy: Return = **23.10%**, MDD = **-1.23%** (Exposure = 2.8%) vs Buy & Hold: Return = **-45.81%**, MDD = **-68.72%**.
  - **Ý nghĩa kinh tế:** Trong năm 2022 khi giá HRC toàn cầu lao dốc, quặng sắt điều chỉnh mạnh và chính sách thắt chặt tiền tệ làm cổ phiếu `HPG` giảm hơn 50%, cơ chế lọc nhiễu tần số cao của **VMD (IMFs)** kết hợp ngưỡng vào lệnh `+0.5%` và tín hiệu cắt lỗ `< 0%` giúp mô hình đứng ngoài thị trường phần lớn chu kỳ giảm giá, **giảm thiểu tổn thất Drawdown vượt trội so với nắm giữ thụ động**.

## 2. Phân rã Chú ý Đa chế độ (Attention Regime Profile)
| regime | n_samples | spatial_gate_weight | temporal_gate_weight | attn_t-9 | attn_t-8 | attn_t-7 | attn_t-6 | attn_t-5 | attn_t-4 | attn_t-3 | attn_t-2 | attn_t-1 | attn_t |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Steel Peak 2021 | 86 | 0.0644 | 0.9356 | 0.1161 | 0.1073 | 0.1028 | 0.1013 | 0.1006 | 0.1001 | 0.0990 | 0.0969 | 0.0924 | 0.0834 |
| Steel Crash 2022 | 249 | 0.1500 | 0.8500 | 0.1150 | 0.1088 | 0.1040 | 0.1022 | 0.1003 | 0.0999 | 0.0988 | 0.0968 | 0.0916 | 0.0826 |
| Test Set 2025-2026 | 308 | 0.5102 | 0.4898 | 0.1717 | 0.1325 | 0.1155 | 0.1069 | 0.0967 | 0.0919 | 0.0825 | 0.0768 | 0.0670 | 0.0585 |

## 3. Phân rã SHAP GradientExplainer: Động lực Kinh tế Cốt lõi
### Top 10 Đặc trưng có đóng góp SHAP cao nhất (Tập Test 2025–2026)
| rank | feature | group | importance_pct | mean_signed_shap |
| --- | --- | --- | --- | --- |
| 1 | ema_10 | Technical Indicators (HPG) | 7.1132 | -0.0019 |
| 2 | usdvnd_rate | Steel Value Chain & Macro | 6.9046 | 0.0012 |
| 3 | bb_middle_20 | Technical Indicators (HPG) | 6.1551 | -0.0014 |
| 4 | hpg_high | HPG Price & Volume | 5.5405 | -0.0006 |
| 5 | ema_50 | Technical Indicators (HPG) | 5.0410 | 0.0004 |
| 6 | bb_upper_20 | Technical Indicators (HPG) | 4.9026 | -0.0013 |
| 7 | vnindex_close | Sector Peers & VNINDEX | 4.8048 | -0.0010 |
| 8 | obv | Technical Indicators (HPG) | 4.7877 | 0.0001 |
| 9 | bb_lower_20 | Technical Indicators (HPG) | 4.7346 | -0.0009 |
| 10 | ema_20 | Technical Indicators (HPG) | 4.6282 | 0.0012 |

### Top 10 Đặc trưng có đóng góp SHAP cao nhất (Giai đoạn Khủng hoảng 2021–2022)
| rank | feature | group | importance_pct | mean_signed_shap |
| --- | --- | --- | --- | --- |
| 1 | nkg_close | Sector Peers & VNINDEX | 7.5607 | -0.0038 |
| 2 | sma_60 | Technical Indicators (HPG) | 5.5482 | 0.0017 |
| 3 | hpg_low | HPG Price & Volume | 5.4353 | 0.0023 |
| 4 | hpg_close | HPG Price & Volume | 5.2101 | 0.0023 |
| 5 | coking_coal_price | Steel Value Chain & Macro | 4.6432 | 0.0019 |
| 6 | atr_14 | Technical Indicators (HPG) | 4.2623 | 0.0012 |
| 7 | dxy_index_lag1 | Steel Value Chain & Macro | 4.0392 | 0.0017 |
| 8 | ema_50 | Technical Indicators (HPG) | 3.9263 | -0.0018 |
| 9 | bb_upper_20 | Technical Indicators (HPG) | 3.6299 | 0.0009 |
| 10 | stoch_k_14 | Technical Indicators (HPG) | 3.5943 | 0.0011 |

### Đóng góp của các Biến Chuỗi Giá trị Thép & Chỉ báo Kỹ thuật Trọng yếu (HRC, Quặng sắt, RSI, HSG/NKG)
| feature | importance_pct | mean_signed_shap |
| --- | --- | --- |
| usdvnd_rate | 6.9046 | 0.0012 |
| vnindex_close | 4.8048 | -0.0010 |
| hrc_steel_price | 1.4119 | -0.0004 |
| hsg_log_return | 1.3083 | -0.0000 |
| nkg_close | 1.3028 | -0.0003 |
| atr_14 | 1.2768 | 0.0001 |
| hsg_close | 1.2576 | -0.0002 |
| coking_coal_price | 1.2193 | 0.0002 |
| iron_ore_price | 1.1825 | -0.0003 |
| dxy_index_lag1 | 1.0364 | -0.0002 |
| rsi_14 | 1.0018 | -0.0000 |
| macd_line | 0.9727 | -0.0001 |
| nkg_log_return | 0.8697 | -0.0000 |
| macd_hist | 0.7957 | -0.0000 |
| hrc_steel_log_return | 0.1397 | 0.0000 |
| iron_ore_log_return | 0.1296 | 0.0000 |