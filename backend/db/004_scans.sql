-- Leaf scans. Replaces local_data/scan_history.json and the duplicate copy that was kept in the
-- browser's localStorage, which could disagree with the server and survived logout.
CREATE TABLE IF NOT EXISTS public.scans (
    scan_id             TEXT PRIMARY KEY,
    user_id             TEXT NOT NULL REFERENCES public.users (user_id) ON DELETE CASCADE,
    field_id            TEXT REFERENCES public.fields (field_id) ON DELETE SET NULL,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    filename            TEXT NOT NULL DEFAULT '',
    crop_mode           TEXT NOT NULL DEFAULT 'paddy',
    crop_name           TEXT NOT NULL DEFAULT '',
    -- Null when the capture gate refused the photo: there is no diagnosis, and a refused scan is
    -- still worth counting, because the refusal rate is how we know the gate is set right.
    disease_id          TEXT,
    disease_name        TEXT,
    confidence          DOUBLE PRECISION,
    severity            TEXT NOT NULL DEFAULT '',
    language            TEXT NOT NULL DEFAULT 'en',
    model_mode          TEXT NOT NULL DEFAULT '',
    quality_score       INTEGER,
    -- 'too_small', 'blurry' or 'not_crop' from ImageQualityService; null when the photo passed.
    block_reason        TEXT,
    top_candidates      JSONB NOT NULL DEFAULT '[]',
    expert_status       TEXT NOT NULL DEFAULT 'Pending Review',
    verified_disease_id TEXT,
    follow_up_note      TEXT
);
CREATE INDEX IF NOT EXISTS scans_user ON public.scans (user_id, created_at DESC);
