-- Farmer cases. Used as it is for the local file; for Supabase, also run 002_supabase_security.sql.
CREATE TABLE IF NOT EXISTS cases (
    number      TEXT PRIMARY KEY,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    status      TEXT NOT NULL CHECK (status IN ('open', 'needs_info', 'answered', 'closed')),
    urgent      INTEGER NOT NULL DEFAULT 0,
    caller      TEXT NOT NULL DEFAULT '',
    language    TEXT NOT NULL,
    crop        TEXT NOT NULL,
    crop_age    TEXT NOT NULL,
    symptoms    TEXT NOT NULL,
    place       TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS case_events (
    id          TEXT PRIMARY KEY,
    number      TEXT NOT NULL REFERENCES cases (number) ON DELETE CASCADE,
    created_at  TEXT NOT NULL,
    actor       TEXT NOT NULL,
    kind        TEXT NOT NULL,
    text        TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS case_events_number ON case_events (number, created_at);
