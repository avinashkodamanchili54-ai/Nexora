-- One check for one farm: the farmer's answers about the leaf, what they mean beside the photo result, and
-- the weather and satellite reading of that farm at the time. Safe to run twice. Needs 004_scans.sql.
ALTER TABLE public.scans ADD COLUMN IF NOT EXISTS answers    JSONB NOT NULL DEFAULT '{}';
ALTER TABLE public.scans ADD COLUMN IF NOT EXISTS verdict    TEXT  NOT NULL DEFAULT '';   -- agrees, disagrees or undecided
ALTER TABLE public.scans ADD COLUMN IF NOT EXISTS conditions JSONB;                       -- measured values only, never a disease
