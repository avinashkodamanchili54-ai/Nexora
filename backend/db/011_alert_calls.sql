-- Phone calls that tell a farmer about new farm alerts. Only for farmers who switched them on.
-- Safe to run twice. Needs 000_accounts.sql.
CREATE TABLE IF NOT EXISTS public.alert_call_consent (
    user_id    TEXT PRIMARY KEY REFERENCES public.users (user_id) ON DELETE CASCADE,
    agreed_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS public.alert_calls (
    call_id     TEXT PRIMARY KEY,
    user_id     TEXT NOT NULL REFERENCES public.users (user_id) ON DELETE CASCADE,
    day         DATE NOT NULL,
    alert_ids   TEXT[] NOT NULL,
    language    TEXT NOT NULL,
    words       TEXT NOT NULL,             -- what the farmer hears
    call_sid    TEXT,                      -- Exotel's id
    status      TEXT NOT NULL,             -- starting, ringing, answered or failed
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (user_id, day)                  -- one call a day, even if two servers run
);
-- No policies on purpose: only the server's own database login may read or write.
ALTER TABLE public.alert_call_consent ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.alert_calls        ENABLE ROW LEVEL SECURITY;
