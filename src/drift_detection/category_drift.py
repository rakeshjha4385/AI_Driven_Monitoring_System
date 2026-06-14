import pandas as pd

from src.drift_detection.psi import (
    calculate_psi
)


def category_level_drift(
        reference_df,
        current_df
):

    results = []

    categories = sorted(
        reference_df["category_id"].unique()
    )

    for category in categories:

        ref = reference_df[
            reference_df["category_id"] == category
        ]

        cur = current_df[
            current_df["category_id"] == category
        ]

        psi = calculate_psi(
            ref["sales"],
            cur["sales"]
        )

        results.append({
            "category_id": category,
            "psi": psi
        })
    return pd.DataFrame(results)

def save_category_drift(
        category_drift_df,
        output_path
):

    category_drift_df.to_csv(
        output_path,
        index=False
    )