import os
import pickle
from pathlib import Path

from sklearn.model_selection import train_test_split

from src.data import CAT_FEATURES, NUM_FEATURES, TARGET, clean_data, read_csv_from_s3
from src.pipeline import build_pipeline, evaluate


def main():
    model_dir = Path(os.getenv("MODEL_DIR", "artifacts"))
    model_dir.mkdir(parents=True, exist_ok=True)

    print("Reading data from S3...")
    df = clean_data(read_csv_from_s3())
    X = df[NUM_FEATURES + CAT_FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("Training...")
    pipe = build_pipeline(alpha=1.0)
    pipe.fit(X_train, y_train)
    print("Test metrics:", evaluate(pipe, X_test, y_test))

    path = model_dir / "model.pkl"
    with open(path, "wb") as f:
        pickle.dump(pipe, f)
    print(f"Model saved to {path}")


if __name__ == "__main__":
    main()
