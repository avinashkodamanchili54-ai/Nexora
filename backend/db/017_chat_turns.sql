-- What was actually said, kept past the end of the conversation.
--
-- Chat sessions live thirty minutes in a JSON file, which is enough to finish one conversation
-- and nothing more. For a trial that asks whether advice changed what a farmer sprayed, the
-- advice itself has to still exist. This is the transcript; farm_notes holds the facts.
CREATE TABLE IF NOT EXISTS public.chat_turns (
    id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id     TEXT NOT NULL,
    session_id  TEXT NOT NULL,
    channel     TEXT NOT NULL DEFAULT 'web' CHECK (channel IN ('web', 'phone')),
    role        TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    text        TEXT NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS chat_turns_user ON public.chat_turns (user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS chat_turns_session ON public.chat_turns (session_id, id);

-- As with 007: RLS on and no policies, so only the server's own database login may read or write.
-- The publishable key is public, and this table holds one farmer's diagnoses and conversations.
ALTER TABLE public.chat_turns ENABLE ROW LEVEL SECURITY;
