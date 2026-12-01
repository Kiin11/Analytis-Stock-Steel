-- ============================================================================
-- File: sql/01_init_schema.sql
-- Dự án: Deep Learning for Strategic Stock Price Predictions (SEA Steel - HPG)
-- Mục đích: Khởi tạo cấu trúc PostgreSQL Data Warehouse đa tài sản
-- Tương thích: PostgreSQL 14+
-- ============================================================================

BEGIN;

-- ----------------------------------------------------------------------------
-- 1. Hàm Trigger tự động cập nhật timestamp khi UPSERT (ON CONFLICT DO UPDATE)
-- ----------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION fn_set_updated_at()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = CURRENT_TIMESTAMP;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- ----------------------------------------------------------------------------
-- 2. Bảng giá cổ phiếu & chỉ số thị trường (Việt Nam / Đông Nam Á)
--    Lưu trữ: HPG (mục tiêu), HSG, NKG (đối chứng ngành), VNINDEX (thị trường)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS market_equity_daily (
    ticker           VARCHAR(10)    NOT NULL,
    trade_date       DATE           NOT NULL,
    open_price       NUMERIC(12, 2),
    high_price       NUMERIC(12, 2),
    low_price        NUMERIC(12, 2),
    close_price      NUMERIC(12, 2),
    adj_close_price  NUMERIC(12, 2) NOT NULL,   -- Chuỗi giá mục tiêu điều chỉnh cổ tức
    volume           BIGINT,
    turnover         NUMERIC(20, 2),
    data_source      VARCHAR(50)    DEFAULT 'vnstock',
    created_at       TIMESTAMP      DEFAULT CURRENT_TIMESTAMP,
    updated_at       TIMESTAMP      DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT pk_market_equity_daily PRIMARY KEY (ticker, trade_date),
    CONSTRAINT chk_equity_ticker_upper CHECK (ticker = UPPER(TRIM(ticker))),
    CONSTRAINT chk_equity_prices_positive CHECK (
        (open_price IS NULL OR open_price > 0) AND
        (high_price IS NULL OR high_price > 0) AND
        (low_price  IS NULL OR low_price  > 0) AND
        (close_price IS NULL OR close_price > 0) AND
        adj_close_price > 0
    ),
    CONSTRAINT chk_equity_high_low CHECK (
        high_price IS NULL OR low_price IS NULL OR high_price >= low_price
    ),
    CONSTRAINT chk_equity_volume_nonneg CHECK (
        (volume IS NULL OR volume >= 0) AND
        (turnover IS NULL OR turnover >= 0)
    )
);

-- Chỉ mục phục vụ lọc theo ngày và tìm kiếm ngược thời gian (Backward Scan / LOCF)
CREATE INDEX IF NOT EXISTS idx_equity_date
    ON market_equity_daily (trade_date);
CREATE INDEX IF NOT EXISTS idx_equity_ticker_date_desc
    ON market_equity_daily (ticker, trade_date DESC);

DROP TRIGGER IF EXISTS trg_equity_updated_at ON market_equity_daily;
CREATE TRIGGER trg_equity_updated_at
    BEFORE UPDATE ON market_equity_daily
    FOR EACH ROW
    EXECUTE FUNCTION fn_set_updated_at();

COMMENT ON TABLE market_equity_daily IS
    'Dữ liệu OHLCV ngày của cổ phiếu mục tiêu (HPG), cổ phiếu cùng ngành (HSG, NKG) và chỉ số thị trường (VNINDEX).';

-- ----------------------------------------------------------------------------
-- 3. Bảng biến số hàng hóa chuỗi giá trị ngành Thép & kinh tế vĩ mô
--    factor_code chuẩn: IRON_ORE, COKING_COAL, HRC_STEEL, USDVND, DXY
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS global_macro_daily (
    factor_code      VARCHAR(20)    NOT NULL,
    trade_date       DATE           NOT NULL,
    price_value      NUMERIC(14, 4) NOT NULL,
    currency_unit    VARCHAR(20),               -- VD: USD/tấn, CNY/tấn, VND/USD, Index
    data_source      VARCHAR(50)    DEFAULT 'yfinance',
    created_at       TIMESTAMP      DEFAULT CURRENT_TIMESTAMP,
    updated_at       TIMESTAMP      DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT pk_global_macro_daily PRIMARY KEY (factor_code, trade_date),
    CONSTRAINT chk_macro_code_upper CHECK (factor_code = UPPER(TRIM(factor_code))),
    CONSTRAINT chk_macro_price_positive CHECK (price_value > 0)
);

CREATE INDEX IF NOT EXISTS idx_macro_date
    ON global_macro_daily (trade_date);
CREATE INDEX IF NOT EXISTS idx_macro_factor_date_desc
    ON global_macro_daily (factor_code, trade_date DESC);

DROP TRIGGER IF EXISTS trg_macro_updated_at ON global_macro_daily;
CREATE TRIGGER trg_macro_updated_at
    BEFORE UPDATE ON global_macro_daily
    FOR EACH ROW
    EXECUTE FUNCTION fn_set_updated_at();

COMMENT ON TABLE global_macro_daily IS
    'Dữ liệu hàng hóa đầu vào/đầu ra ngành thép (Quặng sắt 62%, Than mỡ, Thép HRC) và biến vĩ mô (USD/VND, DXY).';

-- ----------------------------------------------------------------------------
-- 4. Bảng nhật ký ETL (Audit Log - đảm bảo tính tái lập Reproducibility)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS etl_ingestion_log (
    log_id           BIGSERIAL      PRIMARY KEY,
    script_name      VARCHAR(100)   NOT NULL,
    target_table     VARCHAR(50)    NOT NULL,
    asset_code       VARCHAR(20)    NOT NULL,
    rows_upserted    INTEGER        NOT NULL DEFAULT 0,
    min_trade_date   DATE,
    max_trade_date   DATE,
    status           VARCHAR(20)    NOT NULL CHECK (status IN ('SUCCESS', 'FAILED', 'PARTIAL')),
    error_message    TEXT,
    executed_at      TIMESTAMP      DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_etl_log_executed_at
    ON etl_ingestion_log (executed_at DESC);

COMMIT;