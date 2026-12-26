-- Crop waste a farmer wants to sell, and what buyers offer for it. Safe to run twice. Needs 014_spray_diary.sql.
-- No money passes through the app: the buyer pays the farmer directly, and owes us the commission.
CREATE TABLE IF NOT EXISTS public.waste_lots (
    lot_id      TEXT PRIMARY KEY,
    user_id     TEXT NOT NULL REFERENCES public.users (user_id) ON DELETE CASCADE,
    crop        TEXT NOT NULL,
    kind        TEXT NOT NULL,            -- straw, stalks, husk, cobs, leaves or other
    acres       NUMERIC,                  -- a farmer knows the acres; the buyer weighs the tonnes
    tonnes      NUMERIC,                  -- only if the farmer said it
    place       TEXT NOT NULL,            -- village or town
    ready_on    DATE,
    status      TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'agreed', 'collected', 'paid', 'cancelled')),
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS waste_lots_user ON public.waste_lots (user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS waste_lots_open ON public.waste_lots (created_at DESC) WHERE status = 'open';

CREATE TABLE IF NOT EXISTS public.waste_offers (
    offer_id        TEXT PRIMARY KEY,
    lot_id          TEXT NOT NULL REFERENCES public.waste_lots (lot_id) ON DELETE CASCADE,
    buyer_id        TEXT NOT NULL REFERENCES public.buyers (buyer_id) ON DELETE CASCADE,
    price           NUMERIC NOT NULL,     -- rupees a tonne, to the farmer
    accepted_at     TIMESTAMPTZ,
    weighed_tonnes  NUMERIC,              -- filled in by the buyer at collection
    commission      NUMERIC,              -- rupees the buyer owes us, on top of the farmer's price
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (lot_id, buyer_id)
);
CREATE UNIQUE INDEX IF NOT EXISTS waste_one_accepted ON public.waste_offers (lot_id) WHERE accepted_at IS NOT NULL;
-- No policies on purpose: only the server's own database login may read or write.
ALTER TABLE public.waste_lots   ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.waste_offers ENABLE ROW LEVEL SECURITY;
