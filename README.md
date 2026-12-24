# LLM Qualitative Survey Quantifier

[![Launch Live Interactive Dashboard](https://img.shields.io/badge/Live_Dashboard-Launch_Interactive-0284C7?style=for-the-badge)](https://tanveerd1.github.io/llm-qualitative-survey-quantifier/)

**Portfolio Hub:** [tanveerd1.github.io](https://tanveerd1.github.io/) · **Flagship SaaS:** [BehaviorOS](https://github.com/TanveerD1/behavior-os-engine) · **Source:** [github.com/TanveerD1/llm-qualitative-survey-quantifier](https://github.com/TanveerD1/llm-qualitative-survey-quantifier)

**Automated Open-Ended Text Coding, Cohen's Kappa Inter-Rater Validation, and Regression-Ready Behavioral Barrier Export for UX, CX, and M&E Research Teams**

---

## Business Problem

Open-ended survey fields and field-interview transcripts hold the richest *why* behind churn, friction, and low program adoption—but manually reading and tagging **3,000+ verbatims** costs weeks of analyst hours and suffers from inconsistent coder judgment. Without quantified dummy variables, qualitative insights sit stranded in slide decks instead of powering predictive models or executive prioritization.

This pipeline automates the conversion of raw open-ended feedback into **auditable, regression-ready behavioral theme variables** validated against a compact 300-row human-coded gold standard.

---

## Behavioral & Statistical Methodology

1. **Vectorization & Topic Discovery:** Builds a TF-IDF n-gram representation (`1–2` grams) paired with `TruncatedSVD` variance diagnostics and **Non-Negative Matrix Factorization (NMF)** to discover 6 coherent behavioral barriers (with an optional `sentence-transformers` hook guarded for lightweight CPU deployment).
2. **Automated Canonical Labeling:** Uses optimal unique assignment against domain seed lexicons to map latent topics onto actionable barriers: `Hidden Fee Anxiety`, `Onboarding Confusion`, `Trust Deficit`, `Network Latency`, `Feature Value`, and `Support Delay`.
3. **Human-in-the-Loop Validation (`Cohen's Kappa`):** Measures inter-rater agreement between the automated coder and the 300-row human-coded validation set, classifying agreement on the Landis–Koch reliability scale.
4. **Sentiment & Regression Export:** Appends lexicon-based sentiment scores (`[-1, +1]`) and one-hot theme dummies (`outputs/quantified_themes.csv`) ready for direct inclusion in churn or NPS regressions.

---

## Simulated ROI Results

Evaluated on 3,000 open-ended UX/M&E responses with a 300-row human-coded validation benchmark:

- **Time Savings:** Compresses ~40 hours of manual qualitative coding into under 2 seconds of reproducible CPU execution.
- **Verified Reliability:** Achieves strong **Cohen's Kappa** agreement against human coders, proving automated coding meets research-grade reliability standards before scaling.
- **Actionable Signal Separation:** Quantifies exact barrier share, sentiment polarity, and average NPS impact per theme—highlighting negative fee/latency/support pain points versus positive feature drivers.

*(Exact numbers are regenerated into `outputs/summary_metrics.json` and `outputs/summary_report.md`.)*

---

## Visual Results

Static publication-grade charts are exported for native GitHub rendering (interactive Plotly HTML counterparts are also available inside `outputs/`).

### Quantified Behavioral Barriers & Sentiment

![Quantified Qualitative Barriers — Response Volume and Lexicon Sentiment](outputs/theme_distribution_sentiment.png)

### Human-Coded Validation Confusion Matrix

![Human-Coded Validation Confusion Matrix](outputs/validation_confusion_matrix.png)

---

## Architecture Diagram

```mermaid
flowchart LR
    A["Open-Ended Responses\n(3,000 Verbatims)"] --> B["TF-IDF (1–2 grams)\n+ Optional Embedding Hook"]
    B --> C["NMF Topic Discovery\n& TruncatedSVD"]
    C --> D["Canonical Theme Mapper\n+ Lexicon Sentiment"]
    D --> E["outputs/quantified_themes.csv\n(Regression-Ready Dummies)"]
    D --> F["Cohen's Kappa Check\nvs. 300 Human-Coded Rows"]
    D --> G["theme_distribution_sentiment.html"]
    F --> H["validation_confusion_matrix.html\n& summary_metrics.json"]
```

---

## Data Provenance, Assumptions & Limitations

- **Data Provenance:** All reported metrics, theme shares, sentiment scores, and confusion matrices are generated from a deterministic synthetic corpus (`data/generate_synthetic_data.py`, `seed=42`; 3,000 simulated open-ended UX/M&E verbatims plus a 300-row simulated human-coded benchmark)—**not** real customer transcripts or field-interview data.
- **Key Statistical Assumptions:**
  - **Bag-of-Words Representation Limits:** The lightweight CPU default (`TF-IDF` 1–2 grams + `NMF` + lexicon sentiment) captures surface keyword co-occurrence but misses sarcasm, complex negation, idiom, multilingual code-switching (e.g., Sheng/Swahili–English mixes), and nuanced emotional framing unless paired with dense embeddings (`sentence-transformers`) or vetted LLM classification hooks.
  - **Single-Label Assignment vs. Multi-Label Verbatims:** Assigning each response to a single dominant canonical theme understates co-occurring barriers when respondents describe multiple pain points in one comment; multi-label thresholding should be used in real feedback pipelines.
  - **Validation Sample & Coder Drift:** Cohen's κ depends strongly on the size, class balance, and sampling representativeness of the validation benchmark (`N=300`), as well as inter-coder consistency. Human coder rubric drift or rare-class underrepresentation can over- or understate true production reliability.
- **Before Production Deployment:**
  - Build a stratified, double-coded human gold standard from real domain verbatims (including code-switched and ambiguous edge cases), compute per-theme precision/recall alongside Cohen's κ with confidence intervals, and re-audit periodically as product vocabulary evolves.
  - Ensure anonymization/PII scrubbing and research-ethics/data-privacy sign-off before sending any open-ended respondent text to external embedding or LLM APIs.

---

## Quickstart Commands

```powershell
# 1. Install CPU-only dependencies
pip install -r requirements.txt

# 2. Generate deterministic synthetic open-ended corpus + 300 validation rows
python data/generate_synthetic_data.py

# 3. Execute topic quantification and Cohen's Kappa validation pipeline
python src/pipeline.py
```

**Generated Artifacts (`outputs/`):**
- `quantified_themes.csv` — Scored corpus with theme probabilities, sentiment, and dummy columns.
- `theme_distribution_sentiment.html` — Interactive barrier frequency and sentiment chart.
- `validation_confusion_matrix.html` — Interactive confusion matrix vs. human coding.
- `summary_metrics.json` & `summary_report.md` — Executive reliability and theme summary.
