-- What the farmer was told, so the agent can still know it next week.
--
-- The chat session lives 30 minutes in a JSON file. Everything learned in it was lost after that,
-- so a farmer who rang back on Friday about Tuesday's blast had to explain it again, and the agent
-- could contradict its own earlier advice without ever knowing.
--
-- This is the farm's long record: one row per thing worth remembering. It is written by the code
-- that produced the fact, never by the model, so the agent cannot remember something it invented.
CREATE TABLE IF NOT EXISTS public.farm_notes (
    id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id     TEXT NOT NULL,
    -- disease:    a diagnosis the models stood behind
    -- medicine:   a product and dose quoted from the register
    -- monitoring: what the satellite or a field check found
    kind        TEXT NOT NULL CHECK (kind IN ('disease', 'medicine', 'monitoring')),
    subject     TEXT NOT NULL DEFAULT '',          -- the disease, the product, the field
    detail      TEXT NOT NULL DEFAULT '',          -- said back to the farmer as it stands
    field_id    TEXT,
    scan_id     TEXT,
    source      TEXT NOT NULL DEFAULT '',          -- which service wrote it, for tracing
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS farm_notes_user ON public.farm_notes (user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS farm_notes_kind ON public.farm_notes (user_id, kind, created_at DESC);

-- As with 007: RLS on and no policies, so only the server's own database login may read or write.
-- The publishable key is public, and this table holds one farmer's diagnoses and conversations.
ALTER TABLE public.farm_notes ENABLE ROW LEVEL SECURITY;
