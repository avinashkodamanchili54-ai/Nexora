-- Everything the agent did, and whether the farmer agreed to it.
--
-- An agent that can change a farmer's records is only safe to run if what it changed can be read
-- back afterwards. This table is that record. A read tool is logged too, so a wrong answer can be
-- traced to the facts it was built from rather than guessed at later.
CREATE TABLE IF NOT EXISTS public.agent_actions (
    id              BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id         TEXT NOT NULL,
    session_id      TEXT NOT NULL,
    channel         TEXT NOT NULL CHECK (channel IN ('web', 'phone')),
    tool            TEXT NOT NULL,
    arguments       JSONB NOT NULL DEFAULT '{}',
    writes          BOOLEAN NOT NULL DEFAULT FALSE,
    -- Null for a read tool. False means the farmer was asked and said no, so nothing was written.
    confirmed       BOOLEAN,
    outcome         TEXT NOT NULL CHECK (outcome IN ('ok', 'error', 'refused', 'cancelled')),
    result_summary  TEXT NOT NULL DEFAULT '',
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS agent_actions_user ON public.agent_actions (user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS agent_actions_writes ON public.agent_actions (created_at DESC) WHERE writes;
