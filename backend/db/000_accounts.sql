-- Accounts and confirmed leaf reports, for a new Supabase project.
-- Run 000, 001 and 002 together, so the tables are never open to the public key.
CREATE TABLE IF NOT EXISTS public.users (
    user_id             TEXT PRIMARY KEY,
    phone               TEXT NOT NULL UNIQUE,
    email               TEXT,
    name                TEXT NOT NULL,
    password_hash       TEXT NOT NULL,
    preferred_language  TEXT NOT NULL DEFAULT 'en',
    crop_type           TEXT NOT NULL DEFAULT 'Paddy (Rice)',
    crop_mode           TEXT NOT NULL DEFAULT 'paddy',
    farm_profile        JSONB NOT NULL DEFAULT '{}',
    created_at          BIGINT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS users_email ON public.users (LOWER(email));
CREATE TABLE IF NOT EXISTS public.disease_reports (
    id              BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    username        TEXT NOT NULL,
    crop_name       TEXT NOT NULL,
    disease_id      TEXT NOT NULL,
    disease_name    TEXT NOT NULL,
    confidence      DOUBLE PRECISION NOT NULL,
    top_candidates  JSONB NOT NULL DEFAULT '[]',
    qa_transcript   JSONB NOT NULL DEFAULT '[]',
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
