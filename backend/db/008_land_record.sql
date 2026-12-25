-- The land record a field belongs to: survey number, subdivision, LPM number.
--
-- It hangs off the field, not the account, because a farmer with three plots has three survey
-- numbers. users.farm_profile.land can hold only one, which is why it is not the right home for it.
--
-- This is identity, not geometry. A survey number names a parcel in the revenue register; it
-- carries no coordinates, and the recorded extent is the legal extent, which after generations of
-- informal partition often differs from what is actually under the crop. The boundary in
-- fields.boundary is the measurement; this column is the paperwork. Keeping them in separate
-- columns is deliberate, so neither can be mistaken for the other.
--
-- Everything here is told by the farmer and verified by nobody.
ALTER TABLE public.fields ADD COLUMN IF NOT EXISTS land JSONB;

COMMENT ON COLUMN public.fields.land IS
    'Revenue record reference as told by the farmer: state, district, mandal, village, survey_no, '
    'subdivision, lpm_no, recorded_extent_acres, source. Identity only - it gives no boundary.';
