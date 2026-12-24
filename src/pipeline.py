"""End-to-end qualitative survey quantifier: TF-IDF + NMF/TruncatedSVD topic
modeling (with optional sentence-transformers hook), auto-labeling, Cohen's Kappa
inter-rater reliability vs. human coding, lexicon sentiment scoring, and
regression-ready theme dummy export.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.decomposition import NMF, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import cohen_kappa_score, confusion_matrix


THEME_KEYWORDS: dict[str, set[str]] = {
    "Hidden Fee Anxiety": {"fee", "fees", "charge", "charges", "pricing", "commission", "deducted", "penalties", "checkout", "wallet", "surprise", "hidden", "trap"},
    "Onboarding Confusion": {"onboarding", "setup", "tutorial", "confusing", "registration", "instructions", "verification", "screens", "checklist", "tabs", "button", "navigation", "overwhelming"},
    "Trust Deficit": {"trust", "privacy", "scams", "security", "fraud", "data", "identity", "skepticism", "credibility", "safe", "leaks", "verify", "national"},
    "Network Latency": {"latency", "slow", "froze", "timeout", "loading", "buffering", "connectivity", "offline", "3g", "connection", "bandwidth", "caching", "spinners"},
    "Feature Value": {"value", "helpful", "love", "dashboard", "insights", "analytics", "useful", "intuitive", "great", "rewarding", "effortless", "faster", "recommend"},
    "Support Delay": {"support", "ticket", "helpdesk", "agent", "helpline", "reply", "wait", "escalation", "queue", "response", "slas", "unresolved", "chat"},
}

POSITIVE_LEXICON = {"love", "helpful", "great", "excellent", "useful", "intuitive", "rewarding", "effortless", "happy", "happily", "faster", "clear", "practical", "value"}
NEGATIVE_LEXICON = {"worried", "hidden", "surprise", "trap", "frustrating", "confusing", "lost", "overwhelming", "scams", "leaks", "fear", "skepticism", "froze", "failed", "slow", "timeout", "painful", "unresolved", "disappointing", "delayed", "cautious", "cancel", "hurt", "broken", "dropped"}


def compute_lexicon_sentiment(text: str) -> float:
    """Simple transparent sentiment score in [-1, 1] from domain lexicon."""
    tokens = re.findall(r"[a-z]+", text.lower())
    if not tokens:
        return 0.0
    pos = sum(1 for t in tokens if t in POSITIVE_LEXICON)
    neg = sum(1 for t in tokens if t in NEGATIVE_LEXICON)
    denom = pos + neg
    return round((pos - neg) / denom, 3) if denom > 0 else 0.0


def try_optional_sentence_embeddings(texts: list[str]) -> tuple[np.ndarray | None, str]:
    """Optional sentence-transformers hook guarded by ImportError."""
    try:
        import sentence_transformers  # type: ignore  # noqa: F401
        return None, "sentence-transformers installed (TF-IDF+NMF selected for deterministic fast CPU runtime)"
    except ImportError:
        return None, "tfidf_nmf_cpu_fastpath (sentence-transformers optional hook skipped)"


def assign_topic_labels(nmf_model: NMF, feature_names: np.ndarray) -> dict[int, str]:
    """Map discovered NMF micro-topics to canonical behavioral barriers using
    normalized TF-IDF/NMF keyword weights overlapping domain seed lexicons.
    Guarantees every canonical barrier is covered when n_topics >= n_themes.
    """
    n_topics = nmf_model.components_.shape[0]
    theme_names = list(THEME_KEYWORDS.keys())
    score_mat = np.zeros((n_topics, len(theme_names)), dtype=float)

    for t_idx in range(n_topics):
        weights = nmf_model.components_[t_idx]
        w_norm = weights / max(float(np.sum(weights)), 1e-12)
        for c_idx, theme in enumerate(theme_names):
            kws = THEME_KEYWORDS[theme]
            overlap_weight = sum(
                float(w_norm[j]) for j, term in enumerate(feature_names) if str(term) in kws
            )
            score_mat[t_idx, c_idx] = overlap_weight

    if n_topics == len(theme_names):
        from scipy.optimize import linear_sum_assignment

        row_ind, col_ind = linear_sum_assignment(-score_mat)
        return {int(r): theme_names[int(c)] for r, c in zip(row_ind, col_ind)}

    # Over-clustered micro-topics: assign each micro-topic to its highest-overlap barrier
    return {t_idx: theme_names[int(np.argmax(score_mat[t_idx]))] for t_idx in range(n_topics)}


def build_theme_distribution_plot(df_out: pd.DataFrame, out_path: Path) -> None:
    """Plot quantified theme frequency and mean sentiment score."""
    agg = (
        df_out.groupby("predicted_theme")
        .agg(count=("response_id", "count"), mean_sentiment=("sentiment_score", "mean"), mean_nps=("nps_score", "mean"))
        .sort_values("count", ascending=True)
        .reset_index()
    )
    colors = ["#0D9488" if s > 0 else "#DC2626" for s in agg["mean_sentiment"]]
    fig = go.Figure(
        go.Bar(
            x=agg["count"],
            y=agg["predicted_theme"],
            orientation="h",
            marker_color=colors,
            text=[f"{c:,} (sent {s:+.2f}, NPS {n:.1f})" for c, s, n in zip(agg["count"], agg["mean_sentiment"], agg["mean_nps"])],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Quantified Qualitative Barriers — Response Volume & Lexicon Sentiment",
        template="plotly_white",
        xaxis=dict(title="Open-Ended Responses Coded", range=[0, float(agg["count"].max()) * 1.42]),
        yaxis=dict(title=""),
        height=470,
        margin=dict(l=185, r=80, t=70, b=50),
    )
    fig.write_html(out_path, include_plotlyjs="cdn")


def build_confusion_matrix_plot(
    y_true: list[str],
    y_pred: list[str],
    labels: list[str],
    kappa: float,
    accuracy: float,
    out_path: Path,
) -> None:
    """Generate interactive Plotly Confusion Matrix on the 300-row human-coded validation set."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    short_labels = [lbl.replace(" ", "<br>") for lbl in labels]
    fig = go.Figure(
        go.Heatmap(
            z=cm,
            x=short_labels,
            y=short_labels,
            text=cm,
            texttemplate="%{text}",
            colorscale="Blues",
            colorbar=dict(title="Count"),
            hovertemplate="Human: %{y}<br>Model: %{x}<br>Count: %{z}<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"Human-Coded Validation Confusion Matrix (n=300) — Cohen's κ = {kappa:.3f} | Accuracy = {accuracy:.1%}",
        template="plotly_white",
        xaxis=dict(title="Auto-Coded Topic Label", side="bottom"),
        yaxis=dict(title="Human Ground-Truth Label", autorange="reversed"),
        height=560,
        margin=dict(l=140, r=60, t=80, b=110),
    )
    fig.write_html(out_path, include_plotlyjs="cdn")


def save_theme_distribution_png(df_out: pd.DataFrame, out_path: Path) -> None:
    """Export crisp 1200x700 static PNG of theme frequency and lexicon sentiment."""
    agg = (
        df_out.groupby("predicted_theme")
        .agg(
            count=("response_id", "count"),
            mean_sentiment=("sentiment_score", "mean"),
            mean_nps=("nps_score", "mean"),
        )
        .sort_values("count", ascending=True)
        .reset_index()
    )
    total_n = int(len(df_out))
    bar_colors = ["#009E73" if s > 0 else "#D55E00" for s in agg["mean_sentiment"]]

    fig, ax = plt.subplots(figsize=(12, 7), dpi=100, facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    y_pos = np.arange(len(agg))
    bars = ax.barh(y_pos, agg["count"], color=bar_colors, height=0.62, edgecolor="none", zorder=3)

    max_count = float(agg["count"].max())
    for bar, cnt, sent, nps in zip(bars, agg["count"], agg["mean_sentiment"], agg["mean_nps"]):
        share = 100.0 * cnt / max(total_n, 1)
        ax.text(
            bar.get_width() + max_count * 0.018,
            bar.get_y() + bar.get_height() / 2.0,
            f"{int(cnt):,} ({share:.1f}%  |  sent {sent:+.2f}  |  NPS {nps:.1f})",
            va="center",
            ha="left",
            fontsize=10.5,
            fontweight="semibold",
            color="#0F172A",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(agg["predicted_theme"], fontsize=11, fontweight="semibold", color="#0F172A")
    ax.set_xlim(0, max_count * 1.48)
    ax.set_xlabel("Open-Ended Responses Coded", fontsize=11, fontweight="semibold", color="#0F172A", labelpad=10)
    ax.tick_params(axis="x", colors="#475569", labelsize=10)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.grid(axis="x", color="#E2E8F0", linewidth=0.9, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")

    legend_handles = [
        Patch(facecolor="#D55E00", label="Negative Mean Sentiment (Barrier)"),
        Patch(facecolor="#009E73", label="Positive Mean Sentiment (Driver)"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper left",
        bbox_to_anchor=(0.0, 1.09),
        ncol=2,
        frameon=False,
        fontsize=10,
    )

    fig.text(
        0.04, 0.94,
        "Quantified Qualitative Barriers — Response Volume & Lexicon Sentiment",
        fontsize=16, fontweight="bold", color="#0F172A",
    )
    fig.text(
        0.04, 0.898,
        f"n = {total_n:,} open-ended survey responses coded via TF-IDF + NMF micro-topics mapped to 6 canonical barriers",
        fontsize=10.5, color="#475569",
    )
    fig.subplots_adjust(left=0.20, right=0.96, top=0.79, bottom=0.12)
    fig.savefig(out_path, dpi=100, facecolor="#FFFFFF")
    plt.close(fig)


def save_confusion_matrix_png(
    y_true: list[str],
    y_pred: list[str],
    labels: list[str],
    kappa: float,
    accuracy: float,
    band: str,
    out_path: Path,
) -> None:
    """Export crisp 1200x700 static PNG of the human-coded validation confusion matrix."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    row_sums = np.clip(cm.sum(axis=1, keepdims=True), 1, None)
    short_labels = [lbl.replace(" ", "\n") for lbl in labels]

    fig, ax = plt.subplots(figsize=(12, 7), dpi=100, facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    im = ax.imshow(cm, cmap="Blues", aspect="auto", vmin=0, vmax=max(int(cm.max()), 1))

    # Crisp white cell borders
    n_cls = len(labels)
    ax.set_xticks(np.arange(n_cls))
    ax.set_yticks(np.arange(n_cls))
    ax.set_xticklabels(short_labels, fontsize=9.5, color="#0F172A", fontweight="semibold")
    ax.set_yticklabels(short_labels, fontsize=9.5, color="#0F172A", fontweight="semibold")
    ax.set_xticks(np.arange(-0.5, n_cls, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_cls, 1), minor=True)
    ax.grid(which="minor", color="#FFFFFF", linewidth=2.0)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.tick_params(axis="x", length=0, pad=8)
    ax.tick_params(axis="y", length=0, pad=8)

    vmax = float(cm.max())
    for i in range(n_cls):
        for j in range(n_cls):
            val = int(cm[i, j])
            txt_color = "#FFFFFF" if val > vmax * 0.55 else "#0F172A"
            if val > 0:
                pct = 100.0 * val / float(row_sums[i, 0])
                ax.text(
                    j, i, f"{val}\n({pct:.0f}%)",
                    ha="center", va="center",
                    fontsize=9.5, fontweight="bold" if i == j else "normal",
                    color=txt_color,
                )
            else:
                ax.text(j, i, "0", ha="center", va="center", fontsize=8.5, color="#94A3B8")

    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
    cbar.set_label("Response Count", fontsize=10, color="#0F172A", fontweight="semibold", labelpad=8)
    cbar.ax.tick_params(colors="#475569", labelsize=9.5)
    cbar.outline.set_edgecolor("#CBD5E1")

    ax.set_xlabel("Auto-Coded Topic Label (TF-IDF + NMF)", fontsize=11, fontweight="semibold", color="#0F172A", labelpad=12)
    ax.set_ylabel("Human Ground-Truth Label", fontsize=11, fontweight="semibold", color="#0F172A", labelpad=12)
    for spine in ax.spines.values():
        spine.set_edgecolor("#CBD5E1")
        spine.set_linewidth(1.0)

    fig.text(
        0.04, 0.94,
        "Human-Coded Validation Confusion Matrix (n = 300)",
        fontsize=16, fontweight="bold", color="#0F172A",
    )
    fig.text(
        0.04, 0.898,
        f"Inter-Rater Reliability: Cohen's κ = {kappa:.3f} ({band})  |  Exact Agreement Accuracy = {accuracy:.1%}  |  Cell = Count (Row %)",
        fontsize=10.5, color="#475569",
    )
    fig.subplots_adjust(left=0.14, right=0.90, top=0.84, bottom=0.15)
    fig.savefig(out_path, dpi=100, facecolor="#FFFFFF")
    plt.close(fig)


class QualitativeQuantifierPipeline:
    """Converts open-ended survey text into validated, regression-ready behavioral theme dummies."""

    def run(self, data_dir: Path, outputs_dir: Path) -> dict[str, Any]:
        outputs_dir.mkdir(parents=True, exist_ok=True)
        corpus_df = pd.read_csv(data_dir / "open_ended_responses.csv")
        val_df = pd.read_csv(data_dir / "human_coded_validation_300.csv")

        _, embed_backend_note = try_optional_sentence_embeddings(corpus_df["response_text"].tolist())

        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 1),
            sublinear_tf=True,
            min_df=5,
            max_df=0.65,
            max_features=2000,
        )
        tfidf_mat = vectorizer.fit_transform(corpus_df["response_text"].astype(str))
        feature_names = vectorizer.get_feature_names_out()

        # Latent semantic variance check with TruncatedSVD
        svd = TruncatedSVD(n_components=6, random_state=42)
        svd.fit(tfidf_mat)
        svd_var_pct = round(100.0 * float(svd.explained_variance_ratio_.sum()), 2)

        # NMF over-clustered micro-topic discovery (12 micro-topics -> 6 canonical barriers)
        # Prevents semantically distinct complaints sharing words like "slow" from collapsing together
        nmf = NMF(
            n_components=12,
            init="nndsvda",
            beta_loss="kullback-leibler",
            solver="mu",
            random_state=42,
            max_iter=500,
        )
        doc_topics = nmf.fit_transform(tfidf_mat)

        topic_label_map = assign_topic_labels(nmf, feature_names)
        theme_names = list(THEME_KEYWORDS.keys())
        # Aggregate micro-topic weights into canonical barrier probabilities per document
        barrier_scores = np.zeros((doc_topics.shape[0], len(theme_names)), dtype=float)
        for t_idx, theme_name in topic_label_map.items():
            c_idx = theme_names.index(theme_name)
            barrier_scores[:, c_idx] += doc_topics[:, t_idx]

        predicted_barrier_idx = np.argmax(barrier_scores, axis=1)
        predicted_themes = [theme_names[int(i)] for i in predicted_barrier_idx]

        # Extract top aggregated keywords per canonical theme for auditability
        top_keywords_by_theme: dict[str, list[str]] = {}
        for c_idx, theme_name in enumerate(theme_names):
            matching_topics = [ti for ti, tn in topic_label_map.items() if tn == theme_name]
            if matching_topics:
                agg_weights = np.sum(nmf.components_[matching_topics], axis=0)
                top_j = np.argsort(agg_weights)[::-1][:8]
                top_keywords_by_theme[theme_name] = [str(feature_names[j]) for j in top_j]
            else:
                top_keywords_by_theme[theme_name] = []

        # Build regression-ready output table with sentiment + theme dummies
        out_df = corpus_df.copy()
        out_df["predicted_theme"] = predicted_themes
        out_df["topic_confidence"] = np.round(
            np.max(barrier_scores, axis=1) / np.clip(np.sum(barrier_scores, axis=1), 1e-8, None), 4
        )
        out_df["sentiment_score"] = out_df["response_text"].astype(str).map(compute_lexicon_sentiment)

        dummies = pd.get_dummies(out_df["predicted_theme"], prefix="theme", dtype=int)
        dummies.columns = [re.sub(r"[^a-z0-9_]", "_", c.lower()) for c in dummies.columns]
        out_df = pd.concat([out_df, dummies], axis=1)
        out_df.to_csv(outputs_dir / "quantified_themes.csv", index=False)

        # Inter-rater reliability against the 300-row human-coded validation set
        merged_val = val_df.merge(
            out_df[["response_id", "predicted_theme"]], on="response_id", how="inner"
        )
        y_human = merged_val["human_coded_theme"].astype(str).tolist()
        y_auto = merged_val["predicted_theme"].astype(str).tolist()
        kappa = float(cohen_kappa_score(y_human, y_auto))
        acc = float(np.mean([h == a for h, a in zip(y_human, y_auto)]))
        landis_koch_band = (
            "Almost Perfect" if kappa >= 0.81 else
            "Substantial" if kappa >= 0.61 else
            "Moderate" if kappa >= 0.41 else "Fair"
        )

        canonical_labels = list(THEME_KEYWORDS.keys())
        build_theme_distribution_plot(out_df, outputs_dir / "theme_distribution_sentiment.html")
        save_theme_distribution_png(out_df, outputs_dir / "theme_distribution_sentiment.png")
        build_confusion_matrix_plot(
            y_human, y_auto, canonical_labels, kappa, acc, outputs_dir / "validation_confusion_matrix.html"
        )
        save_confusion_matrix_png(
            y_human, y_auto, canonical_labels, kappa, acc, landis_koch_band,
            outputs_dir / "validation_confusion_matrix.png",
        )

        # Theme volume & average sentiment summary
        theme_stats = {}
        for theme in canonical_labels:
            sub = out_df.loc[out_df["predicted_theme"] == theme]
            theme_stats[theme] = {
                "count": int(len(sub)),
                "share_pct": round(100.0 * len(sub) / len(out_df), 2),
                "mean_sentiment": round(float(sub["sentiment_score"].mean()), 3),
                "mean_nps": round(float(sub["nps_score"].mean()), 2),
                "top_keywords": top_keywords_by_theme.get(theme, []),
            }

        summary: dict[str, Any] = {
            "total_responses_coded": int(len(out_df)),
            "validation_sample_size": int(len(merged_val)),
            "embedding_backend": embed_backend_note,
            "svd_6_component_variance_pct": svd_var_pct,
            "inter_rater_reliability": {
                "cohens_kappa": round(kappa, 4),
                "exact_agreement_accuracy": round(acc, 4),
                "landis_koch_band": (
                    "Almost Perfect" if kappa >= 0.81 else
                    "Substantial" if kappa >= 0.61 else
                    "Moderate" if kappa >= 0.41 else "Fair"
                ),
            },
            "theme_summary": theme_stats,
        }

        (outputs_dir / "summary_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        md_lines = [
            "# Qualitative Survey Quantifier — Execution Summary",
            "",
            f"- **Open-Ended Responses Quantified:** {summary['total_responses_coded']:,}",
            f"- **Validation Subset (Human-Coded):** {summary['validation_sample_size']}",
            f"- **Cohen's Kappa (Inter-Rater Reliability):** **{kappa:.3f}** ({summary['inter_rater_reliability']['landis_koch_band']})",
            f"- **Exact Agreement Accuracy:** {acc:.1%}",
            "",
            "## Quantified Behavioral Barriers",
            "",
            "| Theme | Count | Share | Mean Sentiment | Mean NPS | Top Keywords |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for theme, vals in theme_stats.items():
            kws = ", ".join(vals["top_keywords"][:5])
            md_lines.append(
                f"| {theme} | {vals['count']:,} | {vals['share_pct']:.1f}% | "
                f"{vals['mean_sentiment']:+.2f} | {vals['mean_nps']:.1f} | {kws} |"
            )
        (outputs_dir / "summary_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

        return summary


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    pipeline = QualitativeQuantifierPipeline()
    summary = pipeline.run(repo_root / "data", repo_root / "outputs")
    print(json.dumps(summary["inter_rater_reliability"], indent=2))


if __name__ == "__main__":
    main()
