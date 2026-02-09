import yaml
import joblib
import pandas as pd
from datetime import datetime
from pathlib import Path

from src.data_ingestion import load_data
from src.feature_engineering import add_log_grlivarea


def predict(config_path: str):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    model = joblib.load("artifacts/house_price_model.joblib")

    test_df = load_data(config["paths"]["test_data"])
    test_df = add_log_grlivarea(test_df)

    features = config["data"]["features"]

    preds = model.predict(test_df[features])

    artifacts_dir = Path("artifacts")
    artifacts_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    submission_path = artifacts_dir / f"submission_{timestamp}.csv"

    submission = pd.DataFrame({
        "Id": test_df["Id"],
        "SalePrice": preds
    })

    submission.to_csv(submission_path, index=False)
    print(f"Submission saved as {submission_path}")

