# Nexora (KRISHI SAKHI AI) — Singular Abstraction Architecture ("One Unified Crop Health Loop")

> **Core Idea:** Instead of presenting 6 disconnected tools, all of Nexora's capabilities are unified behind **one singular abstraction**: **The Continuous Crop Health Loop** — one AI agronomist (**Sakhi**) that *sees* the leaf, *hears* the farmer, *watches* the weather/satellite, *checks* safety & KCC knowledge, and *calls a human expert* when uncertain.

---

## 1. The Singular Abstraction: One Loop, Any Entry Point

To the farmer (and to any judge/reviewer), Nexora feels like **one single MVP**: **"Protect My Crop From Symptom to Solution."**

```mermaid
flowchart TB
    subgraph S1["1. SENSE (Any Input Enters One Door)"]
        IN1["Leaf Photo"]
        IN2["Voice / Phone Call"]
        IN3["Farm Map + Weather Signal"]
    end

    subgraph S2["2. UNDERSTAND (Verify + Diagnose + Why)"]
        U1["Quality & Context Check<br/>(blurry photo? growth stage? humidity?)"]
        U2["Multi-Signal Diagnosis<br/>(Disease vs. Pest vs. Nutrient)"]
    end

    subgraph S3["3. DECIDE SAFELY (Knowledge + Guardrails)"]
        D1["KCC Knowledge Grounding<br/>(50K+ Verified Advisories)"]
        D2["Safety Filter<br/>(Strip Unsourced Chemical Doses)"]
    end

    subgraph S4["4. ACT IN FARMER'S LANGUAGE (One Voice)"]
        A1["Localized Text / Speech / Call<br/>(English, Telugu, Hindi, Tamil, Kannada)"]
    end

    subgraph S5["5. WATCH & ESCALATE (Continuous Loop)"]
        W1["Farm Timeline & Risk Radar<br/>(Proactive Weather / Outbreak Alerts)"]
        W2{"AI Confident<br/>& Resolved?"}
        W3["Human Expert Review<br/>(Verified Prescription Loop)"]
    end

    IN1 & IN2 & IN3 --> U1 --> U2 --> D1 --> D2 --> A1 --> W1 --> W2
    W2 -->|"No (<60% or unresolved)"| W3 --> W1
    W2 -->|"Yes"| W1
```

---

## 2. How Every Capability Maps Into This Single Feel

Rather than separate "apps" or "tabs", each former MVP is simply **one stage inside the single Sakhi loop**:

| Unified Stage | What It Feels Like to the Farmer | What Happens Under the Hood (Unified) |
|---|---|---|
| **1. Sense** | *"I can show a leaf, speak in my language, or just share my farm pin."* | Leaf photo upload, browser voice, incoming phone call, or satellite/weather trigger all normalize into one **Farmer Context** (`crop, stage, location, language`). |
| **2. Understand** | *"Sakhi checks if my photo is clear, spots the problem, and asks 2–3 smart questions to be sure."* | Image Quality Gate + Leaf Disease Vision + Root-Cause Scoring (*Disease vs. Pest vs. Nutrient* using humidity, urea history, and symptoms). |
| **3. Decide Safely** | *"Sakhi never guesses dangerous chemical doses and backs advice with real Indian agri records."* | Hybrid KCC Knowledge Retrieval (`50K+` Kisan Call Center advisories) + strict Dosage & Restricted-Chemical Safety Filter. |
| **4. Act** | *"Sakhi replies immediately in simple Telugu / Hindi / Tamil / Kannada / English — on screen or by voice."* | Single response generator formats safe guidance into readable cards, regional voice audio, or live phone speech. |
| **5. Watch & Escalate** | *"Sakhi remembers my farm, warns me before weather triggers an outbreak, and brings in an expert if unsure."* | Farm history + Weather/Outbreak Radar + one-click **Expert Case Escalation** when confidence `< 60%` or symptoms persist. |

---

## 3. One-Minute Presentation Script (Explaining It as a Single MVP)

> *"Farmers don't want 6 separate apps — they want **one trusted companion** from the moment a leaf looks wrong until the crop is safe.*
>
> *In **Nexora (Krishi Sakhi AI)**, every feature runs inside **one continuous Crop Health Loop**:*
> 1. ***Sense:*** *A farmer enters by snapping a leaf photo, speaking in their local language, or calling our phone agent.*
> 2. ***Understand:*** *Nexora first checks photo quality, diagnoses the leaf, and cross-checks weather, growth stage, and 3 quick questions to separate disease from pest or nutrient stress.*
> 3. ***Decide Safely:*** *It grounds the answer in 50,000+ real Indian Kisan Call Center advisories while a strict safety filter strips any unsourced chemical dosages.*
> 4. ***Act:*** *The farmer receives clear, actionable guidance in Telugu, Hindi, Tamil, Kannada, or English — by text or voice.*
> 5. ***Watch & Escalate:*** *Finally, Nexora tracks the farm on a weather & outbreak radar for early warnings, and if AI confidence is ever low, it escalates the exact photo and evidence straight to a human agricultural expert."*
