-- Outbreak signals farmers report. Replaces local_data/outbreaks.json.
CREATE TABLE IF NOT EXISTS public.outbreaks (
    signal_id        TEXT PRIMARY KEY,
    user_id          TEXT REFERENCES public.users (user_id) ON DELETE SET NULL,
    location         TEXT NOT NULL,
    crop             TEXT NOT NULL,
    symptom_summary  TEXT NOT NULL,
    severity         TEXT NOT NULL DEFAULT 'Moderate',
    reported_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS outbreaks_when ON public.outbreaks (reported_at DESC);
