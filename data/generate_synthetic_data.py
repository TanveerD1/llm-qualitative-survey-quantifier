"""Deterministic synthetic generator for 3,000 open-ended UX / M&E beneficiary
responses spanning 6 latent behavioral barriers, plus a 300-row human-coded
validation subset for Cohen's Kappa inter-rater reliability testing.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


THEMES: list[str] = [
    "Hidden Fee Anxiety",
    "Onboarding Confusion",
    "Trust Deficit",
    "Network Latency",
    "Feature Value",
    "Support Delay",
]

THEME_PROBS: list[float] = [0.20, 0.21, 0.14, 0.15, 0.16, 0.14]

OPENERS = [
    "Honestly,",
    "During my first week,",
    "From our field visit,",
    "When I tried using the platform,",
    "Overall,",
    "To be direct,",
    "",
]

THEME_PHRASES: dict[str, list[str]] = {
    "Hidden Fee Anxiety": [
        "I worried about hidden fees and surprise transaction charges deducted from my balance",
        "the pricing breakdown was unclear and unexpected service fees made me hesitate before confirming",
        "extra commission charges appeared at checkout without warning and felt like a trap",
        "I stopped midway because I could not tell what total fees or interest penalties would apply",
        "transparent pricing is missing and surprise wallet deductions hurt user confidence",
    ],
    "Onboarding Confusion": [
        "the onboarding tutorial was confusing and I got lost trying to complete account setup steps",
        "too many verification screens and unclear instructions made registration frustrating",
        "I could not figure out which button submits the profile form during initial setup",
        "new users struggle with the cluttered onboarding checklist and vague step prompts",
        "first-time navigation felt overwhelming with too many tabs and missing setup guidance",
    ],
    "Trust Deficit": [
        "I do not fully trust sharing my national ID and personal data with the app yet",
        "people in our community worry about scams privacy leaks and whether their deposits are safe",
        "security assurances were weak so I hesitated to verify my identity or link my account",
        "without stronger credibility signals and fraud protection I fear misusing my savings",
        "data privacy concerns and skepticism about reliability keep me from adopting fully",
    ],
    "Network Latency": [
        "the mobile app froze repeatedly on slow 3G connections and timed out before saving",
        "pages took forever to load during peak hours causing failed uploads and dropped sessions",
        "poor connectivity and heavy screen buffering forced me to retry the same action four times",
        "offline mode is unreliable and slow server latency disrupted our field survey submissions",
        "constant loading spinners and connection timeout errors broke my workflow on mobile",
    ],
    "Feature Value": [
        "the automated savings dashboard and weekly insights are super helpful and saved me time",
        "really love the practical analytics tools because they deliver clear everyday value",
        "the smart alerts and progress trackers made managing goals effortless and rewarding",
        "excellent core functionality that helped our team finish reports faster with better accuracy",
        "the summary reports are intuitive useful and definitely worth continuing to use",
    ],
    "Support Delay": [
        "customer support took three days to reply to my ticket and never resolved the issue",
        "reaching a human agent on the helpline was painful with endless wait times and canned replies",
        "my unresolved escalation sat in the support queue for a week without any status update",
        "slow response times from the helpdesk left our beneficiaries blocked during enrollment",
        "chat support dropped my complaint twice and delayed resolution far too long",
    ],
}

CLOSERS_BY_THEME: dict[str, list[str]] = {
    "Hidden Fee Anxiety": ["please show full fees upfront.", "it made me cancel.", "very frustrating experience."],
    "Onboarding Confusion": ["needs simpler step-by-step guidance.", "almost gave up early.", "please streamline setup."],
    "Trust Deficit": ["better security transparency would help.", "hard to recommend right now.", "still cautious."],
    "Network Latency": ["please optimize for low bandwidth.", "very disruptive in the field.", "needs faster caching."],
    "Feature Value": ["great job by the product team.", "would happily recommend it.", "keep expanding this."],
    "Support Delay": ["urgent issues need faster follow-up.", "please improve ticket SLAs.", "very disappointing."],
}


def generate_qualitative_corpus(
    n_rows: int = 3000,
    n_validation: int = 300,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate open-ended survey text responses and a human-coded validation sample."""
    rng = np.random.default_rng(seed)
    np.random.seed(seed)

    assigned_themes = rng.choice(THEMES, size=n_rows, p=THEME_PROBS)
    channels = rng.choice(["In-App Prompt", "Field Interview", "Post-Onboarding Survey", "Support Exit"], size=n_rows)
    nps_map = {
        "Hidden Fee Anxiety": (3, 7),
        "Onboarding Confusion": (3, 7),
        "Trust Deficit": (2, 6),
        "Network Latency": (2, 6),
        "Feature Value": (8, 11),
        "Support Delay": (1, 5),
    }

    rows: list[dict[str, object]] = []
    for i in range(n_rows):
        theme = str(assigned_themes[i])
        opener = str(rng.choice(OPENERS))
        core = str(rng.choice(THEME_PHRASES[theme]))
        closer = str(rng.choice(CLOSERS_BY_THEME[theme]))

        # Inject 12% realistic mild cross-theme noise clause
        if rng.random() < 0.12:
            other_theme = str(rng.choice([t for t in THEMES if t != theme]))
            extra_word = other_theme.split()[0].lower()
            text = f"{opener} {core}; also briefly noticed {extra_word} issues — {closer}".strip()
        else:
            text = f"{opener} {core}; {closer}".strip()

        lo, hi = nps_map[theme]
        nps = int(rng.integers(lo, hi))
        rows.append({
            "response_id": f"TXT_{i + 1:05d}",
            "channel": str(channels[i]),
            "nps_score": nps,
            "response_text": text,
            "latent_theme": theme,
        })

    full_df = pd.DataFrame(rows)

    # Human-coded 300-row validation subset (stratified-like random sample)
    val_idx = rng.choice(np.arange(n_rows), size=n_validation, replace=False)
    val_df = full_df.iloc[val_idx][["response_id", "response_text", "latent_theme"]].copy()
    val_df = val_df.rename(columns={"latent_theme": "human_coded_theme"}).reset_index(drop=True)

    # Public unlabeled corpus (without latent_theme leak)
    corpus_df = full_df[["response_id", "channel", "nps_score", "response_text"]].copy()
    return corpus_df, val_df


def main() -> None:
    data_dir = Path(__file__).resolve().parent
    data_dir.mkdir(parents=True, exist_ok=True)

    corpus_df, val_df = generate_qualitative_corpus(n_rows=3000, n_validation=300, seed=42)
    corpus_df.to_csv(data_dir / "open_ended_responses.csv", index=False)
    val_df.to_csv(data_dir / "human_coded_validation_300.csv", index=False)

    print(f"Saved {len(corpus_df):,} open-ended responses and {len(val_df)} human-coded validation rows.")
    print(val_df["human_coded_theme"].value_counts().to_string())


if __name__ == "__main__":
    main()
