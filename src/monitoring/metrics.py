def calculate_metrics(df):

    total = len(df)
    anomalies = (df['anomaly'] == -1).sum()

    return {
        "total_records": total,
        "anomaly_count": anomalies,
        "anomaly_percentage": anomalies / total
    }