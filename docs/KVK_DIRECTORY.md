# The KVK directory

A Krishi Vigyan Kendra is the government's own farm science centre — one per rural district,
staffed by scientists who will look at a farmer's crop for free. The app sends farmers there
whenever it is not certain, so "ask your KVK" has to name *which* one.

## What is in it

`backend/app/data/kvk/kvk_directory.json` — **707 centres, 33 states and union territories,
617 districts.** Each record: `state`, `district`, `pin`, `address`.

Coverage per state matches ICAR's own tables: Uttar Pradesh 86, Madhya Pradesh 52, Maharashtra 49,
Rajasthan 47, Bihar 43, Odisha 33, Tamil Nadu 33, Karnataka 31, Gujarat 29, Assam 26,
West Bengal 23, Andhra Pradesh 22, Punjab 20, Telangana 13, and so on down to Lakshadweep 1.

## Where it came from

ICAR publishes a table per state at `icar.org.in/en/node/NNNNN`:

| Node | State | Node | State | Node | State |
|---|---|---|---|---|---|
| 15019 | Haryana | 15034 | Sikkim | 15046 | Puducherry |
| 15020 | Rajasthan | 15035 | Manipur | 15047 | Andhra Pradesh |
| 15021 | Uttar Pradesh | 15036 | Meghalaya | 15048 | Telangana |
| 15022 | Bihar | 15037 | Mizoram | 15049 | Karnataka |
| 15023 | Jharkhand | 15038 | Nagaland | 15050 | Kerala |
| 15029 | A & N Islands | 15039 | Tripura | 15051 | Lakshadweep |
| 15030 | Odisha | 15040 | Maharashtra | 15052 | Himachal Pradesh |
| 15031 | West Bengal | 15041 | Gujarat | 15053 | Jammu and Kashmir |
| 15032 | Assam | 15042 | Goa | 15054 | Ladakh |
| 15033 | Arunachal Pradesh | 15043 | Chhattisgarh | 15055 | Punjab |
| | | 15044 | Madhya Pradesh | 15056 | Uttarakhand |
| | | 15045 | Tamil Nadu | | |

Those tables give the address and the host organisation. The district is parsed out of the
address — ICAR writes it as `Distt. Guntur-522 309`. The raw scrape is kept at
`backend/app/data/kvk/raw.txt` as `state~pin~address`, so the JSON can be rebuilt or corrected
without going back to the website.

## What it deliberately does not have

**No telephone number per centre.** ICAR's public tables do not carry them. Rather than copy a
number from a 2016 or 2020 PDF and have a farmer ring a dead line, every answer carries the
**Kisan Call Centre, 1800-180-1551** — toll free, 6 a.m. to 10 p.m., answered in 22 languages.
One number that is always right beats 707 that may not be. `test_no_centre_claims_a_phone_number_we_do_not_have`
enforces this.

**No latitude or longitude**, so there is no "nearest by GPS". Matching is by **district**, which
is the unit a KVK is organised around. Where the farmer's district has no listed centre, the app
falls back to the same state ordered by postal-code closeness and *says* that is what it did —
`match` is one of `district`, `same_state_nearby_postcode`, `same_state`.

## Where it shows up

- `GET /api/kvk/near?place=&state=&pin=` — falls back to the farmer's saved profile.
- Inside `POST /api/predict/field-check`, as `kvk`, so the scan result names the centre and shows
  a tappable call button.

## If you get the AIKOSH file

The Department of Agriculture & Farmers Welfare publishes a *Krishi Vigyan Kendra Registry*
dataset on AIKOSH (`aikosh.indiaai.gov.in`, 241 KB, updated 25 December 2026) that **does** carry
contact numbers, email IDs and coordinates. It needs an account to download. If you get it, drop
it in and the directory can gain real per-centre phones and true nearest-by-distance; the service
is written so only the data file changes.
