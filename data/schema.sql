-- 가상 장부 (SQLite). 실행 중에 생기는 데이터를 저장한다.
-- 시작할 때 dummy/portfolio.json으로 account와 holdings를 채운다.
-- 시각은 'YYYY-MM-DD HH:MM' 문자열, JSON 칸은 TEXT에 JSON 문자열로 저장한다.

PRAGMA foreign_keys = ON;

-- 예수금 (행은 1개)
CREATE TABLE IF NOT EXISTS account (
    id          INTEGER PRIMARY KEY CHECK (id = 1),
    cash        INTEGER NOT NULL CHECK (cash >= 0),
    updated_at  TEXT    NOT NULL
);

-- 보유 종목
CREATE TABLE IF NOT EXISTS holdings (
    code        TEXT    PRIMARY KEY,
    qty         INTEGER NOT NULL CHECK (qty >= 0),
    avg_price   REAL    NOT NULL CHECK (avg_price >= 0),
    updated_at  TEXT    NOT NULL
);

-- 주문서
CREATE TABLE IF NOT EXISTS orders (
    order_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    code        TEXT    NOT NULL,
    side        TEXT    NOT NULL CHECK (side IN ('BUY', 'SELL')),
    qty         INTEGER NOT NULL CHECK (qty > 0),
    price       INTEGER NOT NULL CHECK (price > 0),
    amount      INTEGER NOT NULL,
    warnings    TEXT    NOT NULL DEFAULT '[]',
    evidence    TEXT    NOT NULL DEFAULT '[]',
    source      TEXT    NOT NULL CHECK (source IN ('USER', 'RULE', 'REBALANCE', 'SPLIT', 'DISCLOSURE')),
    rule_id     INTEGER REFERENCES rules(rule_id),
    status      TEXT    NOT NULL DEFAULT 'PENDING'
                CHECK (status IN ('PENDING', 'APPROVED', 'REJECTED', 'FILLED', 'FAILED')),
    created_at  TEXT    NOT NULL,
    decided_at  TEXT
);

-- 체결 내역
CREATE TABLE IF NOT EXISTS fills (
    fill_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id    INTEGER NOT NULL UNIQUE REFERENCES orders(order_id),
    price       INTEGER NOT NULL,
    qty         INTEGER NOT NULL,
    fee         INTEGER NOT NULL DEFAULT 0,
    tax         INTEGER NOT NULL DEFAULT 0,
    filled_at   TEXT    NOT NULL
);

-- 승인되지 않은 주문은 체결할 수 없다
CREATE TRIGGER IF NOT EXISTS fills_require_approval
BEFORE INSERT ON fills
WHEN (SELECT status FROM orders WHERE order_id = NEW.order_id) IS NOT 'APPROVED'
BEGIN
    SELECT RAISE(ABORT, 'order is not APPROVED');
END;

-- 손절·익절 규칙
CREATE TABLE IF NOT EXISTS rules (
    rule_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    code          TEXT    NOT NULL,
    rule_type     TEXT    NOT NULL CHECK (rule_type IN ('STOP_LOSS', 'TAKE_PROFIT')),
    threshold_pct REAL    NOT NULL,
    base_price    REAL    NOT NULL,
    sell_ratio    REAL    NOT NULL CHECK (sell_ratio > 0 AND sell_ratio <= 1),
    active        INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0, 1)),
    created_at    TEXT    NOT NULL,
    triggered_at  TEXT
);

-- 도구 호출 기록
CREATE TABLE IF NOT EXISTS tool_calls (
    call_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    called_at   TEXT    NOT NULL,
    tool_name   TEXT    NOT NULL,
    args        TEXT    NOT NULL,
    result      TEXT,
    ok          INTEGER NOT NULL CHECK (ok IN (0, 1)),
    error       TEXT
);

-- [확장] 목표 비중
CREATE TABLE IF NOT EXISTS target_weights (
    code          TEXT PRIMARY KEY,
    target_weight REAL NOT NULL CHECK (target_weight >= 0 AND target_weight <= 1),
    updated_at    TEXT NOT NULL
);

-- [확장] 분할매수 계획
CREATE TABLE IF NOT EXISTS split_plans (
    plan_id       INTEGER NOT NULL,
    step          INTEGER NOT NULL,
    code          TEXT    NOT NULL,
    trigger_price INTEGER NOT NULL,
    qty           INTEGER NOT NULL CHECK (qty > 0),
    status        TEXT    NOT NULL DEFAULT 'WAITING'
                  CHECK (status IN ('WAITING', 'ORDERED', 'DONE', 'CANCELLED')),
    order_id      INTEGER REFERENCES orders(order_id),
    created_at    TEXT    NOT NULL,
    PRIMARY KEY (plan_id, step)
);

-- [확장] 매매 일지
CREATE TABLE IF NOT EXISTS journal (
    journal_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    fill_id     INTEGER NOT NULL REFERENCES fills(fill_id),
    reason      TEXT    NOT NULL,
    evidence    TEXT    NOT NULL DEFAULT '[]',
    price       INTEGER NOT NULL,
    memo        TEXT,
    created_at  TEXT    NOT NULL
);
