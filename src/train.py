import yaml
import joblib

from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split

from src.data_ingestion import load_data
from src.preprocessing import build_preprocessor
from src.model import get_model
from src.feature_engineering import add_log_grlivarea


def train(config_path: str):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    df = load_data(config["paths"]["train_data"])
    df = add_log_grlivarea(df)

    features = config["data"]["features"]
    target = config["data"]["target"]

    X = df[features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config["train"]["test_size"],
        random_state=config["train"]["random_state"]
    )

    preprocessor = build_preprocessor(df, features)
    model = get_model(config["model"])

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    joblib.dump(pipeline, "artifacts/house_price_model.joblib")
    print("Model trained and saved")

    return X_test, y_test, pipeline
