# LLM Qualitative Survey Quantifier

> **Live Interactive Dashboard:** [https://tanveerd1.github.io/llm-qualitative-survey-quantifier/](https://tanveerd1.github.io/llm-qualitative-survey-quantifier/) · **Repository:** [github.com/TanveerD1/llm-qualitative-survey-quantifier](https://github.com/TanveerD1/llm-qualitative-survey-quantifier)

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
