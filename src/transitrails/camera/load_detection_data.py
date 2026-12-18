import pandas as pd


def read_monthly_data(loc, prefix):
    from pathlib import Path

    dfs = [pd.read_parquet(pq_file) for pq_file in Path(loc).glob(f"{prefix}*.pq")]
    df = pd.concat(dfs)
    return df.reset_index(drop=True)
