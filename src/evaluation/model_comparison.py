import pandas as pd
from src.config import RESULTS


def save_table(rows, filename):
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / filename, index=False)
    return df
