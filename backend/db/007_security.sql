-- Supabase only, and it must be run with 003 to 006. The publishable key was public, so without
-- this anyone holding it could read every field outline, scan and agent action.
-- No policies are added on purpose: only the server's own database login may read or write.
ALTER TABLE public.fields         ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.seasons        ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.scans          ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.outbreaks      ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.agent_actions  ENABLE ROW LEVEL SECURITY;
