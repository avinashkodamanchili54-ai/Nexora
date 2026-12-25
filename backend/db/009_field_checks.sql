-- What the satellite showed for each saved field, so an answer takes a second instead of half a minute.
-- Safe to run twice. Needs 003_fields.sql.
CREATE TABLE IF NOT EXISTS public.field_checks (
    field_id      TEXT PRIMARY KEY REFERENCES public.fields (field_id) ON DELETE CASCADE,
    place         TEXT NOT NULL,   -- fingerprint of the outline or point that was read. A moved field needs a new check
    checked_on    DATE NOT NULL,
    newest_image  DATE,            -- newest image in the catalogue, cloudy or not. Null: read everything next time
    result        JSONB NOT NULL
);
-- One row for each field and image, kept after the image leaves the 180-day window.
CREATE TABLE IF NOT EXISTS public.field_readings (
    field_id       TEXT NOT NULL REFERENCES public.fields (field_id) ON DELETE CASCADE,
    place          TEXT NOT NULL,
    image_date     DATE NOT NULL,
    ndvi           DOUBLE PRECISION NOT NULL,
    ndmi           DOUBLE PRECISION,
    clear_percent  DOUBLE PRECISION,
    source         TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (field_id, place, image_date)
);
-- No policies on purpose: only the server's own database login may read or write.
ALTER TABLE public.field_checks   ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.field_readings ENABLE ROW LEVEL SECURITY;
