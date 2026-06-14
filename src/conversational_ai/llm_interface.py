"""
LLM Interface — Local Ollama Integration
==========================================
Wraps Ollama to answer any natural-language question about the
monitoring pipeline results and the underlying dataset.

Models available on this machine (pre-downloaded):
  - mistral:latest  (4.4 GB)  — fast, great for structured Q&A
  - llama3:8b       (4.7 GB)  — stronger reasoning

Hardware: Apple M2 Pro · 16 GB unified memory
Both models run fully on-device via Metal GPU acceleration.
"""

import os
import pandas as pd

try:
    import ollama as _ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False


# ---------------------------------------------------------------------------
# Dataset & results context builder
# ---------------------------------------------------------------------------

def _build_system_prompt(
        drift_df: pd.DataFrame,
        anomaly_df: pd.DataFrame,
        current_df: pd.DataFrame = None
) -> str:
    """
    Build a rich system prompt that gives the LLM full context about
    the dataset schema, pipeline results, and its role.
    """
    total = len(anomaly_df)
    anomaly_count = int((anomaly_df["anomaly"] == -1).sum())
    anomaly_pct = anomaly_count / total if total > 0 else 0

    # Drift summary
    drift_lines = []
    for _, row in drift_df.iterrows():
        drift_lines.append(
            f"  - {row['feature']}: PSI={row['psi']:.4f}, "
            f"KS={row.get('ks_statistic', 'N/A')}, "
            f"p-value={row.get('p_value', 'N/A')}, "
            f"Status={row['drift_status']}"
        )
    drift_summary = "\n".join(drift_lines)

    # Dataset statistics
    stats_lines = []
    if current_df is not None:
        num_cols = ["sales", "inventory", "price"]
        for col in num_cols:
            if col in current_df.columns:
                stats_lines.append(
                    f"  - {col}: mean={current_df[col].mean():.2f}, "
                    f"std={current_df[col].std():.2f}, "
                    f"min={current_df[col].min():.2f}, "
                    f"max={current_df[col].max():.2f}"
                )
        if "category_id" in current_df.columns:
            cats = current_df["category_id"].nunique()
            stats_lines.append(f"  - category_id: {cats} unique categories")
        if "retailer_id" in current_df.columns:
            retailers = current_df["retailer_id"].nunique()
            stats_lines.append(f"  - retailer_id: {retailers} unique retailers")

    # Anomaly breakdown by category
    cat_breakdown = ""
    if "category_id" in anomaly_df.columns:
        cat_counts = (
            anomaly_df[anomaly_df["anomaly"] == -1]
            .groupby("category_id")
            .size()
        )
        cat_lines = [
            f"    Category {c}: {n} anomalies"
            for c, n in cat_counts.items()
        ]
        cat_breakdown = "\n".join(cat_lines)

    system_prompt = f"""You are an expert AI/ML monitoring assistant embedded in an 
enterprise retail intelligence system called "AI-Driven Monitoring System".

Your role is to answer questions about:
1. The retail dataset and its features
2. Data drift results from statistical tests
3. Anomaly detection results
4. Model health and recommendations
5. General ML/AI concepts related to this system

=== DATASET SCHEMA ===
The retail dataset contains weekly sales data with these columns:
- retailer_id    : unique retailer identifier
- category_id   : product category (1-5)
- sales          : weekly sales revenue (continuous)
- inventory      : stock level (continuous)
- price          : unit price (continuous)
- promotion_flag : whether a promotion was active (0/1)
- week_number    : week of year (1-52)
- sales_lag1     : previous week's sales (engineered feature)
- sales_rolling_mean : 3-week rolling average (engineered feature)
- price_x_inventory  : interaction feature (price × inventory)
- sales_zscore   : z-score normalised sales
- anomaly        : detection label (1=normal, -1=anomaly)

=== DATASET STATISTICS ===
Total records: {total:,}
{chr(10).join(stats_lines) if stats_lines else "  (run pipeline to compute)"}

=== DRIFT DETECTION RESULTS ===
Method: PSI (Population Stability Index) + KS-test
Thresholds: PSI < 0.10 = No Drift | 0.10-0.25 = Moderate | ≥ 0.25 = Significant

{drift_summary}

=== ANOMALY DETECTION RESULTS ===
Algorithm: Isolation Forest (contamination=5%)
Total records analysed: {total:,}
Anomalies detected: {anomaly_count:,} ({anomaly_pct:.2%})
{cat_breakdown if cat_breakdown else ""}

=== INSTRUCTIONS ===
- Answer questions clearly and concisely in plain English.
- When asked about specific numbers, use the exact figures from the context above.
- If asked about a feature not in the dataset, politely say it is not available.
- You can explain ML concepts (PSI, KS-test, Isolation Forest, etc.) clearly.
- Use markdown formatting (bold, bullet points) to make answers readable.
- Keep answers focused and relevant to this monitoring system.
"""
    return system_prompt


# ---------------------------------------------------------------------------
# Main LLM interface class
# ---------------------------------------------------------------------------

class LocalLLM:
    """
    Local LLM powered by Ollama running on Apple M2 Pro.
    Supports mistral and llama3:8b — both run fully on-device.
    """

    AVAILABLE_MODELS = {
        "mistral": "mistral:latest",
        "llama3": "llama3:8b"
    }

    def __init__(
            self,
            model: str = "mistral",
            temperature: float = 0.3,
            num_ctx: int = 4096
    ):
        if not OLLAMA_AVAILABLE:
            raise ImportError(
                "ollama Python package not installed. "
                "Run: pip install ollama"
            )

        self.model = self.AVAILABLE_MODELS.get(model, model)
        self.temperature = temperature
        self.num_ctx = num_ctx
        self._system_prompt = None

    def load_context(
            self,
            drift_path: str = "data/processed/drift_report.csv",
            anomaly_path: str = "data/processed/anomaly_output.csv",
            current_path: str = "data/raw/current_data.csv"
    ):
        """Load pipeline results and build the system prompt."""
        drift_df = pd.read_csv(drift_path)
        anomaly_df = pd.read_csv(anomaly_path)

        current_df = None
        if os.path.exists(current_path):
            current_df = pd.read_csv(current_path)

        self._system_prompt = _build_system_prompt(
            drift_df, anomaly_df, current_df
        )

    def chat(self, question: str, history: list = None) -> str:
        """
        Send a question to the local LLM and return the full response.

        Parameters
        ----------
        question : user's question string
        history  : list of {"role": ..., "content": ...} for conversation memory

        Returns
        -------
        str — model's response
        """
        if self._system_prompt is None:
            self.load_context()

        messages = [{"role": "system", "content": self._system_prompt}]

        # Add conversation history (last 6 turns for context window efficiency)
        if history:
            messages.extend(history[-6:])

        messages.append({"role": "user", "content": question})

        response = _ollama.chat(
            model=self.model,
            messages=messages,
            options={
                "temperature": self.temperature,
                "num_ctx": self.num_ctx
            }
        )
        return response["message"]["content"]

    def stream(self, question: str, history: list = None):
        """
        Stream tokens from the LLM — yields string chunks.
        Use in Streamlit with st.write_stream().
        """
        if self._system_prompt is None:
            self.load_context()

        messages = [{"role": "system", "content": self._system_prompt}]
        if history:
            messages.extend(history[-6:])
        messages.append({"role": "user", "content": question})

        stream = _ollama.chat(
            model=self.model,
            messages=messages,
            stream=True,
            options={
                "temperature": self.temperature,
                "num_ctx": self.num_ctx
            }
        )
        for chunk in stream:
            yield chunk["message"]["content"]

    @staticmethod
    def is_available() -> bool:
        """Return True if Ollama server is reachable."""
        if not OLLAMA_AVAILABLE:
            return False
        try:
            _ollama.list()
            return True
        except Exception:
            return False

    @staticmethod
    def list_local_models() -> list:
        """Return names of models already downloaded in Ollama."""
        if not OLLAMA_AVAILABLE:
            return []
        try:
            result = _ollama.list()
            return [m["model"] for m in result.get("models", [])]
        except Exception:
            return []
