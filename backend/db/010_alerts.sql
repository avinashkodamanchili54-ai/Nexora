-- The last weather read for each saved field, so alerts still work when the weather service does not answer,
-- and which alerts a farmer has read, so it is the same on every phone. Safe to run twice. Needs 003_fields.sql.
CREATE TABLE IF NOT EXISTS public.field_weather (
    field_id    TEXT PRIMARY KEY REFERENCES public.fields (field_id) ON DELETE CASCADE,
    place       TEXT NOT NULL,   -- the point that was read. A moved field needs new weather
    fetched_at  TIMESTAMPTZ NOT NULL,
    report      JSONB NOT NULL
);
CREATE TABLE IF NOT EXISTS public.alert_reads (
    user_id   TEXT NOT NULL REFERENCES public.users (user_id) ON DELETE CASCADE,
    alert_id  TEXT NOT NULL,
    read_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, alert_id)
);
-- No policies on purpose: only the server's own database login may read or write.
ALTER TABLE public.field_weather ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.alert_reads   ENABLE ROW LEVEL SECURITY;
