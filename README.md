# LLM Qualitative Survey Quantifier

[![Launch Live Interactive Dashboard](https://img.shields.io/badge/Live_Dashboard-Launch_Interactive-0284C7?style=for-the-badge)](https://tanveerd1.github.io/llm-qualitative-survey-quantifier/)

**Portfolio Hub:** [tanveerd1.github.io](https://tanveerd1.github.io/) · **Flagship SaaS:** [BehaviorOS](https://github.com/TanveerD1/behavior-os-engine) · **Source:** [github.com/TanveerD1/llm-qualitative-survey-quantifier](https://github.com/TanveerD1/llm-qualitative-survey-quantifier)

**Turn 3,000+ messy open-ended survey comments into board-ready numbers, sentiment scores, and human-verified action priorities in under 2 seconds.**

### Quick-Jump Table of Contents
- [2. TL;DR Executive Summary (30-Second Read)](#2-tldr-executive-summary-30-second-read)
- [3. The Real-World Business Problem (In Plain English)](#3-the-real-world-business-problem-in-plain-english)
- [4. The Psychology Behind Human Behavior Here](#4-the-psychology-behind-human-behavior-here)
- [5. Data Science Translated (Zero-Jargon Dictionary)](#5-data-science-translated-zero-jargon-dictionary)
- [6. Step-by-Step Pipeline Walkthrough (Input → Output)](#6-step-by-step-pipeline-walkthrough-input--output)
- [7. Visual Results & "How to Read Every Chart" Guide](#7-visual-results--how-to-read-every-chart-guide)
- [8. Benchmark Results & Concrete ROI Impact](#8-benchmark-results--concrete-roi-impact)
- [9. Data Provenance, Honest Limitations & 3-Command Quickstart](#9-data-provenance-honest-limitations--3-command-quickstart)

---

## 2. TL;DR Executive Summary (30-Second Read)

- **What it is:** An automated, CPU-only text-coding engine that reads thousands of open-ended customer or beneficiary comments, sorts them into 6 clear business themes, scores their emotional tone, and checks its own work against human reviewers.
- **Who it is for:** CEOs, Product Managers, Customer Experience (CX) leads, UX researchers, and Monitoring & Evaluation (M&E) directors who drown in free-text feedback.
- **What goes in:** A spreadsheet of raw survey answers (`open_ended_responses.csv`, 3,000 comments) plus a small quality-check sheet tagged by humans (`human_coded_validation_300.csv`, 300 comments).
- **What comes out:** A clean, analysis-ready table (`outputs/quantified_themes.csv`), interactive charts, a validation scorecard proving reliability, and an executive summary (`outputs/summary_report.md`).
- **Bottom-line business impact:** Cuts ~40 hours of manual tagging down to seconds while matching human reviewers **89.33%** of the time (**Cohen's Kappa = 0.8718**, *"Almost Perfect"* agreement)—immediately exposing **Hidden Fee Anxiety** (24.53% of all comments) as the #1 complaint to fix.

---

## 3. The Real-World Business Problem (In Plain English)

Every company and NGO puts a text box at the end of its surveys: *"Tell us why you gave that score."* Those answers contain the real reasons people cancel, abandon onboarding, or lose trust in a program.

The problem is **scale and consistency**:
- Reading and tagging **3,000 written comments** by hand takes roughly a full work week for an analyst.
- Two different analysts often disagree on whether a comment is about *"Trust Deficit"* or *"Onboarding Confusion"*.
- Because free text cannot be dropped into a chart or churn forecast directly, the most honest customer voices end up ignored as a handful of cherry-picked quotes on a slide deck.

**This project solves that bottleneck.** It reads every single comment consistently, tags it with one primary business theme, assigns a mood score from negative to positive, and verifies against a small 300-row human answer key before leadership acts on the numbers.

---

## 4. The Psychology Behind Human Behavior Here

People rarely fill out a blank comment box unless they feel strong emotion—either **relief and value** or **friction and threat**. Three behavioral patterns drive what shows up in open-ended feedback:

1. **Loss Aversion & Surprise-Cost Anger:** Unexpected charges trigger far sharper negative emotion than an upfront price of the same size. That is why **Hidden Fee Anxiety** carries a harsh **-0.731** sentiment and pulls average NPS down to **4.51**, even though customers value core features.
2. **Cognitive Friction & Perceived Incompetence:** When users cannot figure out which button to click during setup (**Onboarding Confusion**, 18.83% of volume, **-0.722** sentiment), they blame the product's clarity—or walk away quietly before ever asking for help.
3. **Reciprocity & Trust Erosion:** **Trust Deficit** is smaller in volume (9.10%) yet carries the darkest mood (**-0.755** sentiment) and low NPS (**3.57**), while **Support Delay** produces the lowest NPS of all (**2.39**) because slow replies signal *"nobody is listening."*

---

## 5. Data Science Translated (Zero-Jargon Dictionary)

> **Everyday Analogy:** Imagine sorting 3,000 paper feedback cards into 6 labeled folders on a big table. Instead of reading each card slowly one by one, you hire a super-fast clerk who looks for telltale word pairs (*"surprise charges"*, *"slow mobile"*, *"ticket SLA"*), puts every card in the best-matching folder, grades its tone from grumpy (`-1`) to thrilled (`+1`), and then lets two senior managers double-check a random stack of 300 cards to prove the clerk is trustworthy.

| Technical Term | Plain-English Meaning | Why It Matters Financially |
| :--- | :--- | :--- |
| **TF-IDF (1–2 grams)** | Counts important single words and two-word phrases while down-weighting filler words like *"the"* or *"is"*. | Lets the system run cheaply on any laptop CPU with zero paid API bills while spotting specific complaints like *"surprise charges"*. |
| **TruncatedSVD (21.45% variance)** | A diagnostic check measuring how much of the writing variety can be summarized in 6 broad directions. | Confirms there really are distinct patterns in the text—not just random chatter—before investing in theme rules. |
| **NMF (Non-Negative Matrix Factorization)** | Groups words that travel together into 6 clean, additive themes (no confusing "negative word recipes"). | Produces transparent, auditable buckets (*"fees, pricing, cancel"*) that executives can inspect and trust—not a black box. |
| **Canonical Theme Mapper** | Matches each discovered word bucket to a clear business label using seed keywords. | Ensures teams always track consistent categories (*Hidden Fee Anxiety*, *Support Delay*) across quarterly surveys. |
| **Optional `sentence-transformers` Hook** | A plug-in upgrade slot for deeper AI reading when you have a GPU or complex slang/multilingual text. | Keeps baseline operating cost at **$0** today while leaving a clean path to handle harder languages later. |
| **Lexicon Sentiment (`-1` to `+1`)** | Scores mood by adding up positive words (*"great, saved"*) vs. negative words (*"disappointing, surprise"*). | Separates what makes customers advocate (**+0.686**) from what makes them churn (**-0.755**), letting teams rank fixes by pain severity. |
| **One-Hot Theme Dummies (`0` or `1`)** | Adds six simple yes/no columns (`1` = comment is about that theme, `0` = not). | Turns raw text into spreadsheet-ready flags that plug straight into churn, renewal, or ROI models. |
| **Cohen's Kappa (`0.8718`)** | A fairness score measuring how well the tool agrees with human reviewers **beyond lucky guessing**. | Protects you from acting on garbage tags; scores above **0.81** count as *"Almost Perfect"* on the Landis–Koch scale. |
| **Exact Agreement Accuracy (`89.33%`)** | Simple percentage of the 300 checked comments where the tool picked the exact same theme as humans. | Easy boardroom sanity check: roughly 9 out of 10 comments match a trained human reviewer. |
| **Confusion Matrix** | A report-card grid showing where the tool gets things right (diagonal) vs. which themes it mixes up. | Pinpoints the exact topic where human rubric tweaks or extra examples will deliver the fastest accuracy boost. |

---

## 6. Step-by-Step Pipeline Walkthrough (Input → Output)

```mermaid
flowchart LR
    A["Input CSV<br/>open_ended_responses.csv<br/>(3,000 comments)"] --> B["Word-Pattern Scoring<br/>TF-IDF (1-2 word phrases)<br/>+ Optional AI Hook"]
    B --> C["Group Into 6 Themes<br/>NMF Topic Discovery +<br/>TruncatedSVD Check"]
    C --> D["Label & Grade Mood<br/>Canonical Theme Mapper +<br/>Sentiment (-1 to +1)"]
    D --> E["outputs/quantified_themes.csv<br/>(Theme labels + 0/1 flags)"]
    D --> F["Quality Audit vs. Humans<br/>human_coded_validation_300.csv<br/>(Cohen's Kappa = 0.8718)"]
    D --> G["outputs/theme_distribution_sentiment.png<br/>& .html"]
    F --> H["outputs/validation_confusion_matrix.png<br/>.html, summary_metrics.json & .md"]
```

1. **Load Raw Survey Data (`data/open_ended_responses.csv`):** Reads 3,000 rows containing 4 exact columns: `response_id`, `channel`, `nps_score`, and `response_text`.
2. **Load Human Quality-Check Key (`data/human_coded_validation_300.csv`):** Reads 300 manually tagged rows containing `response_id`, `response_text`, and `human_coded_theme`.
3. **Extract Key Words & Phrases:** Converts free text into numeric word-pair scores (TF-IDF, 1–2 grams) and checks 6-component variance with TruncatedSVD (**21.45%**). An optional `sentence-transformers` hook is skipped in the fast CPU default.
4. **Discover & Label 6 Themes:** NMF groups recurring phrases into 6 coherent buckets, which are uniquely mapped to `Hidden Fee Anxiety`, `Onboarding Confusion`, `Trust Deficit`, `Network Latency`, `Feature Value`, and `Support Delay`.
5. **Score Sentiment & Build Spreadsheet Flags:** Assigns each row a `topic_confidence` score, a `sentiment_score` (`-1` to `+1`), and six binary columns (`theme_feature_value`, `theme_hidden_fee_anxiety`, `theme_network_latency`, `theme_onboarding_confusion`, `theme_support_delay`, `theme_trust_deficit`).
6. **Audit Against Human Reviewers:** Compares predicted themes against the 300 human-coded rows to compute Cohen's Kappa (**0.8718**), exact agreement (**89.33%**), and the full confusion matrix.
7. **Export Ready-to-Use Deliverables (`outputs/`):**
   - `quantified_themes.csv` — All 3,000 comments enriched with theme, confidence, sentiment, and six 0/1 columns (3,001 lines including header).
   - `theme_distribution_sentiment.png` & `.html` — Static and interactive volume/sentiment breakdown.
   - `validation_confusion_matrix.png` & `.html` — Static and interactive human-vs-model report card.
   - `summary_metrics.json` & `summary_report.md` — Exact audit numbers and executive summary.

---

## 7. Visual Results & "How to Read Every Chart" Guide

*(Interactive versions you can hover and zoom are inside `outputs/` and live on the [Interactive Dashboard](https://tanveerd1.github.io/llm-qualitative-survey-quantifier/).)*

### Chart 1: Quantified Qualitative Barriers — Response Volume & Lexicon Sentiment

![Quantified Qualitative Barriers — Response Volume and Lexicon Sentiment](outputs/theme_distribution_sentiment.png)

- **X-Axis & Y-Axis (In Plain Words):**
  - **Horizontal (X-axis):** Number of open-ended comments assigned to each theme (0 to 1,000+). Longer bars mean more customers brought it up.
  - **Vertical (Y-axis):** The 6 business themes, sorted from most-mentioned at the top (**Hidden Fee Anxiety**, 736) to least-mentioned at the bottom (**Trust Deficit**, 273).
- **What to Look For:**
  - **Burnt-orange bars** mark *negative* mean sentiment (pain points/barriers). **Teal bar** marks *positive* mean sentiment (a growth driver: **Feature Value** at 566 comments, `+0.69` sentiment, `8.2` NPS).
  - Read the label at the end of every bar: `Count (Share% | sent Score | NPS Score)`. Notice how **Support Delay** (`423` comments) is only the 5th-largest bar yet carries the **lowest NPS (2.4)**, while **Trust Deficit** carries the **most negative sentiment (-0.75 rounded / -0.755 exact)**.
- **Business Decision Rule:**
  - Prioritize **Hidden Fee Anxiety** (longest burnt-orange bar, **24.5%** of feedback) for immediate pricing-transparency fixes, pair it with **Onboarding Confusion** (**18.8%**) for UX streamlining, and treat **Support Delay** (`2.4` NPS) as an urgent SLA escalation. Protect and showcase **Feature Value** (the sole teal bar) in marketing copy.

### Chart 2: Human-Coded Validation Confusion Matrix (`n = 300`)

![Human-Coded Validation Confusion Matrix](outputs/validation_confusion_matrix.png)

- **X-Axis & Y-Axis (In Plain Words):**
  - **Horizontal (X-axis):** The label our automated tool *guessed* (`Auto-Coded Topic Label`).
  - **Vertical (Y-axis):** The *true* label chosen by human reviewers (`Human Ground-Truth Label`).
- **What to Look For:**
  - **Dark blue squares running diagonally top-left to bottom-right** mean *perfect agreement*—the stronger the diagonal color, the smarter the tool. Four themes hit **100% exact match**: `Hidden Fee Anxiety` (49), `Network Latency` (54), `Feature Value` (45), and `Support Delay` (43).
  - **Light blue off-diagonal squares** show the only two mix-ups in the entire 300-row audit: **11 `Onboarding Confusion` comments (18%)** were tagged as `Hidden Fee Anxiety`, and **`Trust Deficit` hit 57% exact match (28/49)** because 9 comments (18%) drifted to `Onboarding Confusion` and 12 (24%) drifted to `Feature Value`.
- **Business Decision Rule:**
  - **Green-light automated reporting** when overall Cohen's Kappa exceeds **0.80** (here: **0.872**, *"Almost Perfect"*). Because **`Trust Deficit`** sits at 57% recall, add a quick human spot-check on that single bucket—or swap in dense AI embeddings—before publishing sub-segment privacy/security trends to regulators or the board.

---

## 8. Benchmark Results & Concrete ROI Impact

All numbers below come directly from `outputs/summary_metrics.json`:

| Verified Metric | Result | What It Translates To in Business Terms |
| :--- | :---: | :--- |
| **Responses Quantified** | `3,000` | Replaces ~40 hours of manual reading/tagging with <2 seconds of reproducible CPU runtime. |
| **Human Validation Sample** | `300` (10%) | Team only manually codes 1 in 10 comments to audit quality—cutting analyst effort by **90%**. |
| **Cohen's Kappa Reliability** | `0.8718` (*Almost Perfect*) | Meets research-grade inter-rater standards (Landis–Koch ≥ 0.81) before decisions are made. |
| **Exact Agreement Accuracy** | `89.33%` (268 / 300) | 9 out of 10 automated tags match a human coder verbatim. |
| **#1 Complaint Volume** | **Hidden Fee Anxiety:** `736` (`24.53%`) | Top leverage point: pricing-transparency fix addresses nearly **1 in 4** total survey responses (mean sentiment `-0.731`, NPS `4.51`). |
| **#2 Complaint Volume** | **Onboarding Confusion:** `565` (`18.83%`) | Nearly **1 in 5** comments cite setup confusion (mean sentiment `-0.722`, NPS `4.20`). |
| **Most Severe Sentiment** | **Trust Deficit:** `-0.755` (`273`, `9.10%`) | Smallest share yet sharpest negative tone (NPS `3.57`); early-warning risk for compliance or brand loss. |
| **Lowest NPS Theme** | **Support Delay:** `2.39` NPS (`423`, `14.10%`) | Slow ticket SLAs create the angriest detractors (mean sentiment `-0.578`). |
| **Field / Technical Friction** | **Network Latency:** `437` (`14.57%`) | Low-bandwidth/caching complaints drag NPS to `3.45` (mean sentiment `-0.552`). |
| **Primary Growth Driver** | **Feature Value:** `566` (`18.87%`) | Only positive theme (`+0.686` sentiment, **`8.17` NPS**)—ideal proof point for referrals and expansion. |

---

## 9. Data Provenance, Honest Limitations & 3-Command Quickstart

- **Data Provenance:** All reported metrics, theme counts, sentiment scores, and confusion matrices come from a **deterministic synthetic benchmark dataset** (`data/generate_synthetic_data.py`, `seed=42`; 3,000 simulated open-ended UX/M&E comments plus a 300-row simulated human-coded answer key)—**not** real customer transcripts or field interviews.
- **Honest Statistical Assumptions & Limitations:**
  - **Keyword Blind Spots:** The zero-cost CPU default (`TF-IDF` 1–2 grams + `NMF` + lexicon sentiment) catches direct phrasing well, but can miss sarcasm, subtle negation (*"not bad at all"*), idioms, or multilingual code-switching (e.g., Swahili/Sheng mixed with English).
  - **One Theme per Comment:** Assigning only one primary theme undercounts comments that mention two problems at once (e.g., *"slow app AND surprise fees"*). Real deployments should allow multi-label tagging.
  - **Validation Sensitivity:** `Trust Deficit` showed noticeable overlap (57% exact match in the 300-row check), proving that even an 89.33% overall model can hide weaker performance on a single smaller class. Always inspect the confusion matrix row by row, not just the headline score.
- **Before Production Deployment:**
  - Build a stratified, double-coded human benchmark from real anonymized verbatims (including messy and bilingual responses), track per-theme precision/recall alongside Cohen's Kappa, and re-audit quarterly as product language shifts.
  - Scrub personally identifiable information (PII) and confirm privacy/ethics sign-off before sending any real survey text to external embedding or LLM APIs.

### 3-Command Quickstart

```powershell
# 1. Install CPU-only dependencies
pip install -r requirements.txt

# 2. Generate deterministic synthetic open-ended corpus + 300 validation rows (seed=42)
python data/generate_synthetic_data.py

# 3. Run topic quantification, sentiment scoring, and Cohen's Kappa audit
python src/pipeline.py
```
