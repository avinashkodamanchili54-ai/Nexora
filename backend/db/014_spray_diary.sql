-- What a farmer sprayed, and which crop buyer may see it. Safe to run twice. Needs 000_accounts.sql.
CREATE TABLE IF NOT EXISTS public.sprays (
    spray_id    TEXT PRIMARY KEY,
    user_id     TEXT NOT NULL REFERENCES public.users (user_id) ON DELETE CASCADE,
    crop        TEXT NOT NULL,            -- the key used by the register, such as chilli
    product     TEXT NOT NULL,            -- as the farmer said it, or the register's chemical name
    sprayed_on  DATE NOT NULL,
    acres       NUMERIC,
    source      TEXT NOT NULL,            -- phone or web
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    removed_at  TIMESTAMPTZ               -- a removed entry is kept, so a buyer can see that one was taken out
);
CREATE INDEX IF NOT EXISTS sprays_of_user ON public.sprays (user_id, sprayed_on DESC);

CREATE TABLE IF NOT EXISTS public.buyers (
    buyer_id    TEXT PRIMARY KEY,
    user_id     TEXT NOT NULL UNIQUE REFERENCES public.users (user_id) ON DELETE CASCADE,
    name        TEXT NOT NULL,
    code        TEXT NOT NULL UNIQUE,     -- six digits a farmer can say on the phone
    avoid       JSONB NOT NULL DEFAULT '[]',  -- chemicals this buyer does not accept
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- One row is one farmer's yes. Deleting it stops the sharing at once.
CREATE TABLE IF NOT EXISTS public.buyer_farmers (
    buyer_id    TEXT NOT NULL REFERENCES public.buyers (buyer_id) ON DELETE CASCADE,
    user_id     TEXT NOT NULL REFERENCES public.users (user_id) ON DELETE CASCADE,
    agreed_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (buyer_id, user_id)
);
CREATE INDEX IF NOT EXISTS buyer_farmers_user ON public.buyer_farmers (user_id);
-- No policies on purpose: only the server's own database login may read or write.
ALTER TABLE public.sprays        ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.buyers        ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.buyer_farmers ENABLE ROW LEVEL SECURITY;
