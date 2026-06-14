import os
import pandas as pd

from src.conversational_ai.llm_interface import LocalLLM


class MonitoringAssistant:
    """
    Monitoring chatbot with two modes:
      - LLM mode   : uses local Ollama (mistral / llama3) — answers ANY question
                     about the dataset, ML concepts, recommendations, etc.
      - Rule-based : instant keyword-matching fallback when Ollama is offline
    """

    def __init__(self, model: str = "mistral", use_llm: bool = True):
        self.anomaly_df = pd.read_csv("data/processed/anomaly_output.csv")
        self.drift_df = pd.read_csv("data/processed/drift_report.csv")
        self.use_llm = use_llm
        self.llm = None

        if use_llm:
            try:
                self.llm = LocalLLM(model=model)
                self.llm.load_context()
            except Exception:
                self.llm = None

    def answer(self, question: str, history: list = None) -> str:
        """Return a plain string answer (non-streaming)."""
        if self.llm and LocalLLM.is_available():
            try:
                return self.llm.chat(question, history=history)
            except Exception as exc:
                return (
                    f"⚠️ LLM error: {exc}\n\n"
                    + self._rule_based(question)
                )
        return self._rule_based(question)

    def stream_answer(self, question: str, history: list = None):
        """Yield streamed tokens from the LLM."""
        if self.llm and LocalLLM.is_available():
            yield from self.llm.stream(question, history=history)
        else:
            yield self._rule_based(question)

    # ------------------------------------------------------------------
    # Rule-based fallback (keyword matching)
    # ------------------------------------------------------------------

    def _rule_based(self, question: str) -> str:
        q = question.lower().strip()

        if any(k in q for k in ["highest drift", "most drift", "worst drift"]):
            top = self.drift_df.sort_values("psi", ascending=False).iloc[0]
            return (
                f"The feature with the highest drift is "
                f"**{top['feature']}** with PSI = **{top['psi']:.4f}** "
                f"({top['drift_status']})."
            )

        if any(k in q for k in ["significant drift", "critical"]):
            sig = self.drift_df[self.drift_df["drift_status"] == "Significant Drift"]
            if sig.empty:
                return "✅ No significant drift detected."
            return (
                f"🔴 **{len(sig)} feature(s)** with significant drift: "
                + ", ".join(f"**{r['feature']}** (PSI={r['psi']:.4f})"
                            for _, r in sig.iterrows())
            )

        if any(k in q for k in ["drift", "psi", "ks"]):
            lines = []
            for _, r in self.drift_df.iterrows():
                icon = {"No Drift": "🟢", "Moderate Drift": "🟡",
                        "Significant Drift": "🔴"}.get(r["drift_status"], "⚪")
                lines.append(
                    f"{icon} **{r['feature']}**: PSI={r['psi']:.4f} — {r['drift_status']}"
                )
            return "\n\n".join(lines)

        if any(k in q for k in ["anomaly rate", "percentage"]):
            total = len(self.anomaly_df)
            count = int((self.anomaly_df["anomaly"] == -1).sum())
            return f"Anomaly rate: **{count/total:.2%}** ({count:,} / {total:,} records)."

        if any(k in q for k in ["anomal", "outlier"]):
            count = int((self.anomaly_df["anomaly"] == -1).sum())
            return f"**{count:,} anomalies** detected out of {len(self.anomaly_df):,} records."

        if any(k in q for k in ["stable", "healthy", "status", "summary"]):
            sig = len(self.drift_df[self.drift_df["drift_status"] == "Significant Drift"])
            count = int((self.anomaly_df["anomaly"] == -1).sum())
            pct = count / len(self.anomaly_df)
            if sig == 0 and pct <= 0.10:
                return f"✅ System is stable. No significant drift and anomaly rate ({pct:.2%}) within threshold."
            return f"⚠️ {sig} feature(s) with significant drift. {count:,} anomalies ({pct:.2%})."

        return (
            "⚠️ Ollama is not running — rule-based mode active.\n\n"
            "Start Ollama with: `ollama serve`\n\n"
            "I can answer: drift, anomalies, system health."
        )

