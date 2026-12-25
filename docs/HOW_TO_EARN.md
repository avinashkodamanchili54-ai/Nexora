# How Krishi Sakhi earns, without charging the farmer

## The rule everything here follows

The farmer is the **user**. The farmer is the **beneficiary**. The farmer is never the **payer**.

A household with two acres and one harvest's cash flow cannot buy advice, and the Kisan Call
Centre - which this app's assistant already draws on - is free to them because the government
pays for it. Charging for advisory would put us behind a free incumbent and in front of the
poorest customer in the market. Every stream below is paid by an institution that needs
something only a farmer's field can prove.

One model is excluded on principle: **commission on pesticide and fertiliser sales.** It pays us
more when we diagnose disease, and the diagnosis is the farmer's spending decision. This
codebase contained a guard that pushed the healthy class down by 0.3 whenever the model leaned
toward disease; it has been removed. We will not take revenue that rewards that bias.

---

## Stream 1 - Crop residue marketplace *(nearest to revenue)*

**Who pays:** compressed biogas (CBG) plants, biomass pellet makers, biomass co-firing buyers.
**What the farmer gets:** cash for straw they currently burn.

**Why it works:** 1,929 CBG plants are registered in India and only 217 commissioned. Feedstock
supply is a named reason. The published guidance favours an aggregator-mediated collection model
"since individual farmers rarely supply enough volume". The buyers exist, they are starved, and
the stated blocker is aggregation.

**Why it is ours to win:** aggregation is an information problem - *which field, how many acres,
harvested in which week, inside which plant's catchment*. Step 4 of our satellite pipeline
already answers it. On the trial run it returned `no_green_crop` for 10 of 14 fields; that was
harvest detection working. An NDVI collapse over a mapped boundary is a residue signal, and it
refreshes every few days from free imagery.

**The product is the map, not the directory.** Anyone can list buyers on a webpage. Nobody else
can hand a plant manager a district-wide, weekly residue-availability layer.

**Money:** a per-tonne fee or a subscription from the buyer for verified, scheduled supply.

**Numbers to verify locally, not to quote:** straw-bank price around Rs 1,600/t, other sources
Rs 2,000-3,000/t, and Rs 2,800 (Punjab) to Rs 3,600/t (Chhattisgarh) delivered; CSE's 5 TPD model
assumes a Rs 1,000-1,500/t gate price; farmer-side collection, baling and transport around
Rs 800-1,000/t. So the farmer nets roughly Rs 600-800 a tonne - real, and thin enough that timing
is what decides whether it happens at all.

**What kills it:** straw is bulky and low in value density, so beyond roughly 50 km the economics
die - the map is only worth anything inside a catchment. If no baler is reachable, nothing moves
whatever the price. And the window between harvest and the next sowing is short; miss it and the
field is burned.

---

## Stream 2 - Rice carbon MRV *(largest, slowest)*

**Who pays:** carbon buyers and project developers.
**What the farmer gets:** a share of credits - added income, not a deduction.

In June 2026 the Bureau of Energy Efficiency published **BM AG04.002** under the Indian Carbon
Market, a formal crediting pathway for improved rice cultivation that recognises Alternate
Wetting and Drying, intermittent flooding, aerobic cultivation and direct-seeded rice. The
commercial problem is proving a field actually did it, cheaply, across thousands of smallholders.

**We built the measurement by accident.** `planting_guess` finds the day of lowest Sentinel-1 VH
backscatter followed by a >=3 dB rise, because a flooded field reflects little radar and
reflection climbs as the crop emerges. That is a flood detector. Read it across the whole season
instead of one event and it reports the wetting-and-drying cycle - the MRV signal itself.

**What kills it:** the baseline erodes if a farmer diversifies away from rice, so the revenue
depends on them continuing to grow it. The 40-50% methane-reduction figures in circulation are
unverified. And Mitti Labs is already doing SAR-based rice MRV, reportedly with Google, across
70,000+ farmers in Karnataka, Andhra Pradesh and Telangana - our own states.

---

## Stream 3 - FPO licensing *(fastest first rupee)*

**Who pays:** Farmer Producer Organisations.
**What the farmer gets:** the whole app, free, through their FPO.

One commercial conversation reaches 500-1,000 farmers instead of acquiring them one at a time,
which is why the industry moved to this channel after direct-to-farmer economics failed. FPOs
have budget to sell into: up to Rs 18 lakh over three years per FPO under the central scheme,
plus a credit guarantee facility.

**Sellable today:** the satellite field check, weather and spray windows, the disease library,
scan history, five languages. This is the only stream that needs no new capability - just a
working scanner.

---

## Stream 4 - Verification for insurers and lenders

**Who pays:** crop insurers, banks, NBFCs.
**What the farmer gets:** faster claims, and a loan sized on evidence rather than on a guess.

Our field check already produces a boundary, an NDVI and NDMI time series, a count of cloud-free
views, the satellite and orbit used, and a refusal with a defensible reason. That is sown-area
and claim verification. Longer sales cycle, larger contracts, and it reuses the one feature that
is production grade today.

---

## Stream 5 - Residue-compliance traceability for exporters *(the new one)*

**Who pays:** rice exporters, processors and contract-farming buyers.
**What the farmer gets:** access to a premium buyer they cannot reach alone.

Indian rice consignments get rejected abroad on pesticide residue limits, and the exporter
carries that loss. What an exporter needs is an auditable record, per field, of what was
recommended, what was applied, and when - tied to a boundary and a harvest date.

**We already store every piece of it:** scan history with disease, severity, confidence and
timestamp; the spray guidance that was shown; the field outline; the satellite-derived harvest
date. It needs assembling into a per-field record, not inventing.

This is the stream with the strongest tie to the diagnosis feature, and - unlike input
commission - it pays us more when the farmer sprays *less*.

---

## Sequence

| Phase | Stream | What has to be built |
|---|---|---|
| Now | 3 - FPO licensing | a working scanner, nothing else |
| ~3 months | 1 - residue marketplace | harvest window + acreage per field, as a district layer |
| ~6 months | 5 - exporter traceability | a per-field evidence record from data already stored |
| ~6-12 months | 4 - insurers and lenders | the same record, plus an audit trail |
| ~12 months | 2 - carbon MRV | season-long water regime from the Sentinel-1 series |

Streams 1, 2, 4 and 5 are all the same engine pointed at four buyers: **a per-field, per-season,
satellite-backed evidence record.** Build that once.

---

## What is not true yet

The app is roughly 55% of an MVP. One feature is production grade - the satellite field check.
The scanner serves nothing until a model loads. Steps 4 and 5 of the geospatial pipeline are
built but unproven: of 26 saved fields, 0 are usable for a real check. None of these streams earn
anything before that is fixed, and saying otherwise to a jury invites the one question that has
no good answer.
