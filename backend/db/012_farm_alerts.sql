-- Every alert a farmer was given, with whether it was read and whether it was told on a phone call.
-- It replaces alert_reads, which knew only the ids. Safe to run twice. Needs 003_fields.sql.
CREATE TABLE IF NOT EXISTS public.farm_alerts (
    user_id     TEXT NOT NULL REFERENCES public.users (user_id) ON DELETE CASCADE,
    alert_id    TEXT NOT NULL,
    field_id    TEXT REFERENCES public.fields (field_id) ON DELETE CASCADE,  -- empty for a leaf photo
    kind        TEXT NOT NULL,          -- weather, disease_risk, satellite or photo
    severity    TEXT NOT NULL,
    content     JSONB NOT NULL,         -- the code and the measured values
    is_read     BOOLEAN NOT NULL DEFAULT false,
    read_at     TIMESTAMPTZ,
    told_at     TIMESTAMPTZ,            -- heard on a phone call
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    show_until  TIMESTAMPTZ NOT NULL,   -- yesterday's "rain tomorrow" must not be told today
    PRIMARY KEY (user_id, alert_id)
);
CREATE INDEX IF NOT EXISTS farm_alerts_unread ON public.farm_alerts (user_id, show_until) WHERE NOT is_read;
-- No policies on purpose: only the server's own database login may read or write.
ALTER TABLE public.farm_alerts ENABLE ROW LEVEL SECURITY;
