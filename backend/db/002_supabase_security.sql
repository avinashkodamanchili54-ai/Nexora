-- Supabase only. The publishable key was public, so without this anyone could read these tables with it.
-- No policies are added on purpose: only the server's own database login may read or write.
ALTER TABLE public.users ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.disease_reports ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.cases ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.case_events ENABLE ROW LEVEL SECURITY;
