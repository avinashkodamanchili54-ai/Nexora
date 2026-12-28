# Krishi Sakhi revenue model

**Type: B2B2C.** Farmers use it free. Businesses pay us.

> Prices, volumes and costs are our estimates. No customer has signed yet.

## How the money flows

```mermaid
flowchart LR
    F["Farmer<br/>uses it free"]
    K["Krishi Sakhi"]
    E["Exporter"]
    W["Crop waste buyer"]
    G["Grant or CSR"]
    K -->|"Free advice by phone and web"| F
    E -->|"₹300 a farmer each season<br/>+ ₹15,000 set-up"| K
    K -->|"Spray records, shared with the farmer's yes"| E
    W -->|"Full price for the waste"| F
    W -->|"5% on top"| K
    G -->|"₹5 lakh, once, year 1 only"| K
```

## Who pays

| Who pays | Model | Price | What they get |
|---|---|---|---|
| **Exporters** | B2B service fee | ₹300 a farmer each season, plus ₹15,000 set-up | Spray records, and a warning before a risky spray |
| **Crop waste buyers** | B2B marketplace commission | 5% on top of the farmer's price | Waste from many small farms in one place |
| **Grant or CSR** | Start-up money | ₹5 lakh, once | Safer spraying and less burning |
| **Farmers** | Free | ₹0 | Advice, and cash for waste |

**We never earn from pesticide or fertiliser sales**, so our advice stays honest.

## One example of each

| | Sum | We earn |
|---|---|---|
| Exporter with 300 farmers, first season | 300 × ₹300 + ₹15,000 | **₹1,05,000** |
| Farmer sells 2 tonnes of waste at ₹1,000 | Farmer gets the full ₹2,000. Buyer pays 5% extra | **₹100** |

## Growth

```mermaid
xychart-beta
    title "Income (bars) and cost (line), in lakh rupees"
    x-axis ["Year 1", "Year 2", "Year 3", "Year 5"]
    y-axis "Lakh rupees" 0 --> 180
    bar [9.45, 12.25, 40.5, 163]
    line [8.49, 10.85, 31.5, 110]
```

| In lakh rupees | Year 1 | Year 2 | Year 3 | Year 5 |
|---|---:|---:|---:|---:|
| Exporters: farmer fees | 3.90 | 9.00 | 24.00 | 60.00 |
| Exporters: set-up fees | 0.45 | 0.75 | 1.50 | 3.00 |
| Crop waste commission | 0.10 | 2.50 | 15.00 | 100.00 |
| Grant or CSR | 5.00 | 0 | 0 | 0 |
| **Income** | **9.45** | **12.25** | **40.50** | **163.00** |
| Cost | 8.49 | 10.85 | 31.50 | 110.00 |
| **Left** | **+0.96** | **+1.40** | **+9.00** | **+53.00** |

## Where year 5 income comes from

```mermaid
pie showData
    title Year 5 income, in lakh rupees
    "Crop waste commission" : 100
    "Exporter farmer fees" : 60
    "Exporter set-up fees" : 3
```

If the waste business does not happen at all, year 5 still leaves about **+₹8 lakh** from exporters.

## What is built

| Part | State |
|---|---|
| Spray diary, export warning, exporter page | Built |
| Waste listing, offers, acceptance, 5% fee worked out | Built |
| Online payments and invoices | Not built. Buyers pay farmers directly |

Full plan, costs, risks and sources: [BUSINESS_PLAN.md](BUSINESS_PLAN.md)
