import numpy as np
import pandas as pd

def add_log_grlivarea(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["log_GrLivArea"] = np.log1p(df["GrLivArea"])
    return df
