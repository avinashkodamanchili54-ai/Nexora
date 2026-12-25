Step 7 test rules, written before any weather was compared with calls (24 Dec 2026)
- Records: Kisan Call Centre paddy "Plant Protection" calls, 2013-2025. Blast call = question mentions blast. PROXY: questions, not confirmed outbreaks.
- Unit: district and week. 8 districts with most calls in each state.
- Weather: NASA POWER hourly at the district town. Night = 20:00 to 06:00.
- Method: a good-for-blast night has mean 20-26 C and mean humidity >= 90%. Main signal = number of such nights in the 14 nights before the week. Second signal = 7 in a row within those 14.
- Seasonal guess: district average x time of year (3 yearly waves per state), learned from the other years only.
- Weather model: the same plus the signal, learned from the other years only.
- Judged on each left-out year. High week = at least 10 calls and blast share at least 2x the district average.
- PASS only if, in the left-out years, weather raises the AUC by at least 0.02 and the 95% range (resampling state-years) is above 0, and the Poisson score also improves.
