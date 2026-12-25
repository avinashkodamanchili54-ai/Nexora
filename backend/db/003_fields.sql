-- Fields and their seasons. Until now a farmer could own exactly one field, because it was a
-- JSON blob in users.farm_profile. These tables give a farmer as many as they actually farm.
-- Postgres only. Run 007_security.sql after this, or the public key can read these rows.
CREATE TABLE IF NOT EXISTS public.fields (
    field_id            TEXT PRIMARY KEY,
    user_id             TEXT NOT NULL REFERENCES public.users (user_id) ON DELETE CASCADE,
    name                TEXT NOT NULL DEFAULT '',
    center_lat          DOUBLE PRECISION,
    center_lon          DOUBLE PRECISION,
    -- [[lon, lat], ...] in the order geospatial_service expects. Fewer than 4 corners means
    -- the field cannot be measured; field_store.usable_for_prediction() decides, not a stored flag,
    -- so the answer cannot go stale when the outline is edited.
    boundary            JSONB NOT NULL DEFAULT '[]',
    state               TEXT NOT NULL DEFAULT '',
    district            TEXT NOT NULL DEFAULT '',
    acreage             DOUBLE PRECISION,
    irrigated           BOOLEAN,
    -- Daily satellite monitoring reads this field only when the farmer has said yes.
    consent_monitoring  BOOLEAN NOT NULL DEFAULT FALSE,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS fields_user ON public.fields (user_id, created_at);

CREATE TABLE IF NOT EXISTS public.seasons (
    season_id     TEXT PRIMARY KEY,
    field_id      TEXT NOT NULL REFERENCES public.fields (field_id) ON DELETE CASCADE,
    crop          TEXT NOT NULL,
    variety       TEXT NOT NULL DEFAULT '',
    -- Null is honest: an unknown sowing date must not become a guessed one. The growth stage
    -- is left unknown rather than invented when this is missing.
    sowing_date   DATE,
    harvest_date  DATE,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS seasons_field ON public.seasons (field_id, sowing_date DESC);
