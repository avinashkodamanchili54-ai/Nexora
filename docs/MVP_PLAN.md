# Krishi Sakhi: MVP plan

Checked and revised 25 December 2026. The first version of this plan was tested against the real accounts, files and
photos before building. What did not hold up was changed.

## The one journey

1. A farmer calls and describes a crop problem in Telugu.
2. The agent asks for the crop, its age and the symptoms, one question at a time.
3. If the farmer asks for an expert, or the cause is unclear, it asks permission to save the case.
4. After a clear yes, it saves the case and says a six-digit number twice.
5. An expert reads the case on a web page and replies in the farmer's language.
6. The farmer calls again, presses 1, types the number and hears the reply.
7. The farmer says better, same or worse. "Worse" sends the case back as urgent.

This worked from start to finish on this Mac with the real Sarvam AI and Telugu text.
**It has not been tried on a real phone call yet.**

## What the checks changed

| First plan | What we found | Now |
|---|---|---|
| Build everything on Supabase first | It is offline, so it would block all other work | Cases are in a local file, `backend/local_data/cases.db`. Setting `CASES_DB_URL` moves new cases to Supabase |
| The caller's number must match to hear a reply | Exotel says it may leave the number out | The case number is enough to listen. When both numbers are known, only the phone that opened the case can answer or change it. Three wrong tries end the lookup in that call |
| Four new tables | The journey needs only two | `cases` and `case_events`. Farm seasons and scan history come later |
| Farmer or AI decides when to save | Real test: the AI forgot the request and kept asking questions | Code remembers the request, checks the details and asks for the yes |
| Trust the new leaf model's 96.9% | About half of its test photos show a plant that is also in its training photos | 95.3% on 602 photos where no near-copy was found. On the same 150 photos: new model 145 right, old one 120. The app now uses the new one |
| Match 43 doses to the pesticide register | Needs an expert | Doses are hidden in the disease list. Restricted products are not shown |
| Fix growth stages for paddy | The journey uses the age the farmer says, and the day ranges need an expert | Moved after the MVP |

## Status

| Step | State |
|---|---|
| Voice agent opens a case, with consent | Built and tested |
| Expert page, open only to accounts in `EXPERT_USER_IDS` | Built. Tested with a stand-in login, because Supabase is offline |
| Farmer hears the reply, then better, same or worse | Built and tested |
| Better leaf model | In use. Weakest: hispa, 53 of 63 found; brown spot, 45 of 51 |
| Unsourced doses hidden | Done |
| Database down shows "not available", not "wrong password" | Done. The public Supabase key is no longer used |
| Supabase tables | SQL ready in `backend/db/`. **Not run, and not tested on Supabase** |
| Real phone call | **Not done** |
| Automatic tests on GitHub, backups, always-on server | **Not done** |

## Next, in this order

1. Start the phone server and tunnel, put the new address in Exotel, and open one case on a real call. This does not
   need Supabase. Everything so far used typed text, so noise and misheard words are the biggest unknown.
2. A Telugu speaker checks the sentences in `backend/app/services/case_flow.py`.
3. **You:** restore the project in Supabase and change the database password. The old one was pushed to GitHub.
   Put the new address in `backend/.env` as `SUPABASE_DB_URL`.
4. Look at the real `users` and `disease_reports` tables, then run `001_cases.sql` and `002_supabase_security.sql`
   together. The second blocks the public key from all four tables. Then set `CASES_DB_URL` and test sign-in.
5. **You:** the expert signs up. Run `scripts/expert_id.py` with their number, ask them to confirm the account, and put
   the id in `EXPERT_USER_IDS`. Agree on the times they will open the page.
6. Before any real farmer calls: a daily backup, and a way to delete a farmer's cases.
7. Automatic tests on GitHub and an always-on server.

## Known limits

- Anyone who has a case number can hear that reply. The call never reads out a name or phone number.
- Sign-up does not prove who owns a phone. So expert access belongs to one account, after the expert confirms it is theirs.
- If Exotel leaves out the caller's number, anyone with the case number can change that case.
- There is no message to the farmer when the expert replies. The farmer must call again.
- In one day: 3 new cases from one phone, 50 from calls without a number, 100 in all. A caller can fake a number, so this stops pranks, not a planned attack.
- The expert gets no message about a new case and must open the page. Agree on fixed times, such as morning and evening.
- The leaf photos all come from one collection. Accuracy on farmers' own phones is unknown.
- The new leaf model file is 113 MB, too big for GitHub. Without it the app uses the two older models.
- Exotel, Sarvam and the tunnel run on trial or free credit and can stop.

## Not in the MVP

All crops, survey-number lookup, automatic outgoing calls, SMS, market prices, field-worker dispatch, LangChain,
LangGraph and several agents.
