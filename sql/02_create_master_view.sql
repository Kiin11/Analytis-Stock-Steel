-- ============================================================================
-- File: sql/02_create_master_view.sql
-- Dự án: Deep Learning for Strategic Stock Price Predictions (SEA Steel - HPG)
-- Mục đích:
--   1. vw_hpg_master_daily   : View đồng bộ đa tài sản theo Master Calendar của HPG (LOCF)
--   2. fn_get_master_dataset : Hàm trích xuất linh hoạt theo mã cổ phiếu, khung ngày & độ trễ múi giờ
--   3. vw_data_quality_audit : View kiểm tra nhanh độ phủ ngày, số dòng và mức độ trễ LOCF
-- ============================================================================

BEGIN;

-- ----------------------------------------------------------------------------
-- 1. MASTER VIEW CHO HPG (Áp dụng Causal Forward-Fill - LOCF nghiêm ngặt)
--    Lưu ý múi giờ:
--    - HSG, NKG, VNINDEX, IRON_ORE, COKING_COAL, HRC_STEEL, USDVND: <= h.trade_date
--    - DXY (đóng cửa phiên Mỹ sau HOSE 14:45 ICT): < h.trade_date (trễ 1 phiên)
--      để triệt tiêu rủi ro rò rỉ dữ liệu trong ngày (intraday look-ahead bias).
-- ----------------------------------------------------------------------------
CREATE OR REPLACE VIEW vw_hpg_master_daily AS
WITH hpg_base AS (
    SELECT
        h.trade_date,
        h.open_price,
        h.high_price,
        h.low_price,
        h.close_price,
        h.adj_close_price,
        -- Tự động quy đổi toàn bộ O/H/L về cùng hệ giá điều chỉnh cổ tức
        -- (Nếu dữ liệu nạp đã điều chỉnh sẵn thì hệ số tỷ lệ = 1.0)
        ROUND(h.open_price * (h.adj_close_price / NULLIF(h.close_price, 0)), 2) AS adj_open_price,
        ROUND(h.high_price * (h.adj_close_price / NULLIF(h.close_price, 0)), 2) AS adj_high_price,
        ROUND(h.low_price  * (h.adj_close_price / NULLIF(h.close_price, 0)), 2) AS adj_low_price,
        h.volume,
        h.turnover,
        -- Tỷ suất sinh lời log nội tại của HPG: ln(P_t / P_{t-1})
        CASE
            WHEN LAG(h.adj_close_price) OVER (ORDER BY h.trade_date) > 0 THEN
                ROUND(
                    LN(h.adj_close_price / LAG(h.adj_close_price) OVER (ORDER BY h.trade_date))::NUMERIC,
                    6
                )
            ELSE NULL
        END AS hpg_log_return
    FROM market_equity_daily h
    WHERE h.ticker = 'HPG'
)
SELECT
    h.trade_date,

    -- Nhóm 1: Dữ liệu nội tại HPG (hệ giá điều chỉnh đồng nhất để tính 15 chỉ báo kỹ thuật)
    h.adj_open_price                                AS hpg_open,
    h.adj_high_price                                AS hpg_high,
    h.adj_low_price                                 AS hpg_low,
    h.adj_close_price                               AS hpg_close,
    h.close_price                                   AS hpg_raw_close,
    h.volume                                        AS hpg_volume,
    h.turnover                                      AS hpg_turnover,
    h.hpg_log_return,

    -- Nhóm 2: Cổ phiếu đối chứng ngành & Thị trường chung (LOCF <= trade_date)
    hsg.adj_close_price                             AS hsg_close,
    hsg.volume                                      AS hsg_volume,
    nkg.adj_close_price                             AS nkg_close,
    nkg.volume                                      AS nkg_volume,
    vni.adj_close_price                             AS vnindex_close,
    vni.volume                                      AS vnindex_volume,

    -- Nhóm 3: Hàng hóa chuỗi giá trị ngành Thép & Vĩ mô (LOCF nghiêm ngặt)
    iron.price_value                                AS iron_ore_price,
    coal.price_value                                AS coking_coal_price,
    hrc.price_value                                 AS hrc_steel_price,
    fx.price_value                                  AS usdvnd_rate,
    dxy.price_value                                 AS dxy_index_lag1,

    -- Cột kiểm soát độ trễ ngày (staleness) phục vụ kiểm toán dữ liệu Chương 4
    (h.trade_date - iron.trade_date)                AS iron_ore_lag_days,
    (h.trade_date - hrc.trade_date)                 AS hrc_steel_lag_days,
    (h.trade_date - dxy.trade_date)                 AS dxy_lag_days,

    -- Cờ kiểm tra dòng đầy đủ dữ liệu (Python lọc WHERE is_complete_row = TRUE thay vì dùng bfill)
    (
        h.adj_open_price    IS NOT NULL AND
        h.adj_high_price    IS NOT NULL AND
        h.adj_low_price     IS NOT NULL AND
        h.adj_close_price   IS NOT NULL AND
        h.hpg_log_return    IS NOT NULL AND
        hsg.adj_close_price IS NOT NULL AND
        nkg.adj_close_price IS NOT NULL AND
        vni.adj_close_price IS NOT NULL AND
        iron.price_value    IS NOT NULL AND
        coal.price_value    IS NOT NULL AND
        hrc.price_value     IS NOT NULL AND
        fx.price_value      IS NOT NULL AND
        dxy.price_value     IS NOT NULL
    ) AS is_complete_row

FROM hpg_base h

-- Đồng bộ HSG (LOCF)
LEFT JOIN LATERAL (
    SELECT e.adj_close_price, e.volume
    FROM market_equity_daily e
    WHERE e.ticker = 'HSG'
      AND e.trade_date <= h.trade_date
    ORDER BY e.trade_date DESC
    LIMIT 1
) hsg ON TRUE

-- Đồng bộ NKG (LOCF)
LEFT JOIN LATERAL (
    SELECT e.adj_close_price, e.volume
    FROM market_equity_daily e
    WHERE e.ticker = 'NKG'
      AND e.trade_date <= h.trade_date
    ORDER BY e.trade_date DESC
    LIMIT 1
) nkg ON TRUE

-- Đồng bộ VN-INDEX (LOCF)
LEFT JOIN LATERAL (
    SELECT e.adj_close_price, e.volume
    FROM market_equity_daily e
    WHERE e.ticker = 'VNINDEX'
      AND e.trade_date <= h.trade_date
    ORDER BY e.trade_date DESC
    LIMIT 1
) vni ON TRUE

-- Đồng bộ Quặng sắt 62% Fe (LOCF)
LEFT JOIN LATERAL (
    SELECT g.price_value, g.trade_date
    FROM global_macro_daily g
    WHERE g.factor_code = 'IRON_ORE'
      AND g.trade_date <= h.trade_date
    ORDER BY g.trade_date DESC
    LIMIT 1
) iron ON TRUE

-- Đồng bộ Than mỡ luyện cốc (LOCF)
LEFT JOIN LATERAL (
    SELECT g.price_value, g.trade_date
    FROM global_macro_daily g
    WHERE g.factor_code = 'COKING_COAL'
      AND g.trade_date <= h.trade_date
    ORDER BY g.trade_date DESC
    LIMIT 1
) coal ON TRUE

-- Đồng bộ Thép cuộn cán nóng HRC (LOCF)
LEFT JOIN LATERAL (
    SELECT g.price_value, g.trade_date
    FROM global_macro_daily g
    WHERE g.factor_code = 'HRC_STEEL'
      AND g.trade_date <= h.trade_date
    ORDER BY g.trade_date DESC
    LIMIT 1
) hrc ON TRUE

-- Đồng bộ Tỷ giá USD/VND (LOCF)
LEFT JOIN LATERAL (
    SELECT g.price_value, g.trade_date
    FROM global_macro_daily g
    WHERE g.factor_code = 'USDVND'
      AND g.trade_date <= h.trade_date
    ORDER BY g.trade_date DESC
    LIMIT 1
) fx ON TRUE

-- Đồng bộ Chỉ số DXY (Áp dụng nghiêm ngặt trade_date < h.trade_date do lệch múi giờ Mỹ - VN)
LEFT JOIN LATERAL (
    SELECT g.price_value, g.trade_date
    FROM global_macro_daily g
    WHERE g.factor_code = 'DXY'
      AND g.trade_date <= (h.trade_date - INTERVAL '1 day')::DATE
    ORDER BY g.trade_date DESC
    LIMIT 1
) dxy ON TRUE

ORDER BY h.trade_date ASC;

COMMENT ON VIEW vw_hpg_master_daily IS
    'Master View đồng bộ hóa dữ liệu HPG với HSG, NKG, VNINDEX và 5 biến hàng hóa/vĩ mô theo chuẩn Causal Forward-Fill (LOCF).';

-- ----------------------------------------------------------------------------
-- 2. HÀM TRÍCH XUẤT LINH HOẠT CHO PYTHON PIPELINE & ROBUSTNESS CHECK
--    Cho phép đổi mã mục tiêu (HPG / HSG / NKG), chọn khoảng ngày và bật/tắt trễ DXY.
-- ----------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION fn_get_master_dataset(
    p_target_ticker  VARCHAR DEFAULT 'HPG',
    p_start_date     DATE    DEFAULT '2018-01-01',
    p_end_date       DATE    DEFAULT CURRENT_DATE,
    p_strict_us_lag  BOOLEAN DEFAULT TRUE,
    p_only_complete  BOOLEAN DEFAULT TRUE
)
RETURNS TABLE (
    trade_date         DATE,
    target_open        NUMERIC(12, 2),
    target_high        NUMERIC(12, 2),
    target_low         NUMERIC(12, 2),
    target_close       NUMERIC(12, 2),
    target_volume      BIGINT,
    target_turnover    NUMERIC(20, 2),
    target_log_return  NUMERIC(10, 6),
    hpg_close          NUMERIC(12, 2),
    hsg_close          NUMERIC(12, 2),
    nkg_close          NUMERIC(12, 2),
    vnindex_close      NUMERIC(12, 2),
    iron_ore_price     NUMERIC(14, 4),
    coking_coal_price  NUMERIC(14, 4),
    hrc_steel_price    NUMERIC(14, 4),
    usdvnd_rate        NUMERIC(14, 4),
    dxy_index          NUMERIC(14, 4)
)
LANGUAGE sql
STABLE
AS $$
    WITH target_base AS (
        SELECT
            e.trade_date,
            ROUND(e.open_price * (e.adj_close_price / NULLIF(e.close_price, 0)), 2) AS adj_open,
            ROUND(e.high_price * (e.adj_close_price / NULLIF(e.close_price, 0)), 2) AS adj_high,
            ROUND(e.low_price  * (e.adj_close_price / NULLIF(e.close_price, 0)), 2) AS adj_low,
            e.adj_close_price AS adj_close,
            e.volume,
            e.turnover,
            CASE
                WHEN LAG(e.adj_close_price) OVER (ORDER BY e.trade_date) > 0 THEN
                    ROUND(
                        LN(e.adj_close_price / LAG(e.adj_close_price) OVER (ORDER BY e.trade_date))::NUMERIC,
                        6
                    )
                ELSE NULL
            END AS log_ret
        FROM market_equity_daily e
        WHERE e.ticker = UPPER(TRIM(p_target_ticker))
    ),
    aligned AS (
        SELECT
            t.trade_date,
            t.adj_open          AS target_open,
            t.adj_high          AS target_high,
            t.adj_low           AS target_low,
            t.adj_close         AS target_close,
            t.volume            AS target_volume,
            t.turnover          AS target_turnover,
            t.log_ret           AS target_log_return,
            p_hpg.adj_close_price AS hpg_close,
            p_hsg.adj_close_price AS hsg_close,
            p_nkg.adj_close_price AS nkg_close,
            p_vni.adj_close_price AS vnindex_close,
            m_iron.price_value    AS iron_ore_price,
            m_coal.price_value    AS coking_coal_price,
            m_hrc.price_value     AS hrc_steel_price,
            m_fx.price_value      AS usdvnd_rate,
            m_dxy.price_value     AS dxy_index
        FROM target_base t
        LEFT JOIN LATERAL (
            SELECT adj_close_price FROM market_equity_daily
            WHERE ticker = 'HPG' AND trade_date <= t.trade_date
            ORDER BY trade_date DESC LIMIT 1
        ) p_hpg ON TRUE
        LEFT JOIN LATERAL (
            SELECT adj_close_price FROM market_equity_daily
            WHERE ticker = 'HSG' AND trade_date <= t.trade_date
            ORDER BY trade_date DESC LIMIT 1
        ) p_hsg ON TRUE
        LEFT JOIN LATERAL (
            SELECT adj_close_price FROM market_equity_daily
            WHERE ticker = 'NKG' AND trade_date <= t.trade_date
            ORDER BY trade_date DESC LIMIT 1
        ) p_nkg ON TRUE
        LEFT JOIN LATERAL (
            SELECT adj_close_price FROM market_equity_daily
            WHERE ticker = 'VNINDEX' AND trade_date <= t.trade_date
            ORDER BY trade_date DESC LIMIT 1
        ) p_vni ON TRUE
        LEFT JOIN LATERAL (
            SELECT price_value FROM global_macro_daily
            WHERE factor_code = 'IRON_ORE' AND trade_date <= t.trade_date
            ORDER BY trade_date DESC LIMIT 1
        ) m_iron ON TRUE
        LEFT JOIN LATERAL (
            SELECT price_value FROM global_macro_daily
            WHERE factor_code = 'COKING_COAL' AND trade_date <= t.trade_date
            ORDER BY trade_date DESC LIMIT 1
        ) m_coal ON TRUE
        LEFT JOIN LATERAL (
            SELECT price_value FROM global_macro_daily
            WHERE factor_code = 'HRC_STEEL' AND trade_date <= t.trade_date
            ORDER BY trade_date DESC LIMIT 1
        ) m_hrc ON TRUE
        LEFT JOIN LATERAL (
            SELECT price_value FROM global_macro_daily
            WHERE factor_code = 'USDVND' AND trade_date <= t.trade_date
            ORDER BY trade_date DESC LIMIT 1
        ) m_fx ON TRUE
        LEFT JOIN LATERAL (
            SELECT price_value FROM global_macro_daily
            WHERE factor_code = 'DXY'
              AND trade_date <= (
                  CASE
                      WHEN p_strict_us_lag THEN (t.trade_date - INTERVAL '1 day')::DATE
                      ELSE t.trade_date
                  END
              )
            ORDER BY trade_date DESC LIMIT 1
        ) m_dxy ON TRUE
        WHERE t.trade_date BETWEEN p_start_date AND p_end_date
    )
    SELECT *
    FROM aligned
    WHERE NOT p_only_complete
       OR (
           target_open       IS NOT NULL AND
           target_high       IS NOT NULL AND
           target_low        IS NOT NULL AND
           target_close      IS NOT NULL AND
           target_log_return IS NOT NULL AND
           hpg_close         IS NOT NULL AND
           hsg_close         IS NOT NULL AND
           nkg_close         IS NOT NULL AND
           vnindex_close     IS NOT NULL AND
           iron_ore_price    IS NOT NULL AND
           coking_coal_price IS NOT NULL AND
           hrc_steel_price   IS NOT NULL AND
           usdvnd_rate       IS NOT NULL AND
           dxy_index         IS NOT NULL
       )
    ORDER BY trade_date ASC;
$$;

-- ----------------------------------------------------------------------------
-- 3. VIEW KIỂM TOÁN CHẤT LƯỢNG DỮ LIỆU (Chạy sau mỗi lần nạp ETL)
-- ----------------------------------------------------------------------------
CREATE OR REPLACE VIEW vw_data_quality_audit AS
SELECT
    'EQUITY'                    AS asset_group,
    ticker                      AS asset_code,
    COUNT(*)                    AS total_rows,
    MIN(trade_date)             AS first_date,
    MAX(trade_date)             AS last_date,
    COUNT(*) FILTER (WHERE open_price IS NULL OR high_price IS NULL OR low_price IS NULL OR close_price IS NULL) AS null_ohlc_rows,
    COUNT(*) FILTER (WHERE volume IS NULL OR volume = 0) AS zero_or_null_vol_rows
FROM market_equity_daily
GROUP BY ticker

UNION ALL

SELECT
    'MACRO'                     AS asset_group,
    factor_code                 AS asset_code,
    COUNT(*)                    AS total_rows,
    MIN(trade_date)             AS first_date,
    MAX(trade_date)             AS last_date,
    0                           AS null_ohlc_rows,
    0                           AS zero_or_null_vol_rows
FROM global_macro_daily
GROUP BY factor_code

ORDER BY asset_group, asset_code;

-- Alias phục vụ chuẩn đặt tên trong CODE_RULES.md
CREATE OR REPLACE VIEW vw_hpg_master_dataset AS
SELECT * FROM vw_hpg_master_daily;

COMMIT;