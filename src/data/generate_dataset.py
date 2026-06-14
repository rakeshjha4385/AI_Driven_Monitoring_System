import os
import numpy as np
import pandas as pd


def generate_dataset(
        n_records: int = 1000,
        drift: bool = False,
        random_seed: int = 42
):
    """
    Generate enterprise monitoring dataset.

    Parameters
    ----------
    n_records : int
        Number of records.

    drift : bool
        Whether to inject drift.

    random_seed : int
        Random seed.

    Returns
    -------
    pd.DataFrame
    """

    np.random.seed(random_seed)

    df = pd.DataFrame({
        "retailer_id": np.random.randint(1000, 1010, n_records),
        "category_id": np.random.randint(1, 6, n_records),

        "sales": np.random.normal(
            loc=500,
            scale=50,
            size=n_records
        ),

        "inventory": np.random.normal(
            loc=300,
            scale=30,
            size=n_records
        ),

        "price": np.random.normal(
            loc=20,
            scale=3,
            size=n_records
        ),

        "promotion_flag": np.random.choice(
            [0, 1],
            size=n_records,
            p=[0.8, 0.2]
        ),

        "week_number": np.random.randint(
            1,
            53,
            n_records
        )
    })

    # -------------------------------------------------
    # Inject anomalies
    # -------------------------------------------------

    anomaly_indices = np.random.choice(
        n_records,
        int(n_records * 0.05),
        replace=False
    )

    df.loc[
        anomaly_indices,
        "sales"
    ] = df.loc[
        anomaly_indices,
        "sales"
    ] * 3

    # -------------------------------------------------
    # Inject drift
    # -------------------------------------------------

    if drift:

        # Sales distribution shifted
        df["sales"] = df["sales"] * 1.40

        # Inventory reduced
        df["inventory"] = df["inventory"] * 0.80

        # Price increase
        df["price"] = df["price"] * 1.15

        # Promotion pattern changed
        df["promotion_flag"] = np.random.choice(
            [0, 1],
            size=n_records,
            p=[0.6, 0.4]
        )

    return df


def create_reference_and_current_datasets():

    raw_dir = "data/raw"

    os.makedirs(raw_dir, exist_ok=True)

    # ---------------------------------------------
    # Reference dataset
    # ---------------------------------------------

    reference_df = generate_dataset(
        n_records=5000,
        drift=False,
        random_seed=42
    )

    reference_path = os.path.join(
        raw_dir,
        "reference_data.csv"
    )

    reference_df.to_csv(
        reference_path,
        index=False
    )

    # ---------------------------------------------
    # Current dataset with drift
    # ---------------------------------------------

    current_df = generate_dataset(
        n_records=5000,
        drift=True,
        random_seed=43
    )

    current_path = os.path.join(
        raw_dir,
        "current_data.csv"
    )

    current_df.to_csv(
        current_path,
        index=False
    )

    print(f"Reference dataset saved: {reference_path}")
    print(f"Current dataset saved: {current_path}")

    print("\nReference Dataset Shape:")
    print(reference_df.shape)

    print("\nCurrent Dataset Shape:")
    print(current_df.shape)

    print("\nSample Drift Introduced:")
    print("Sales       : +40%")
    print("Inventory   : -20%")
    print("Price       : +15%")
    print("Promotion   : Distribution Changed")


if __name__ == "__main__":
    create_reference_and_current_datasets()