import os
import pickle
from pathlib import Path

from sklearn.model_selection import train_test_split

from src.data import CAT_FEATURES, NUM_FEATURES, TARGET, clean_data, read_csv_from_s3


def main():
    model_path = Path(os.getenv("MODEL_DIR", "artifacts")) / "model.pkl"
    with open(model_path, "rb") as f:
        model = pickle.load(f)

    df = clean_data(read_csv_from_s3())
    X = df[NUM_FEATURES + CAT_FEATURES]
    y = df[TARGET]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    out = X_test.copy()
    out["price"] = y_test
    out["prediction"] = model.predict(X_test).round(2)

    half = len(out) // 2  # test уже перемешан split'ом, половины случайные
    base = out.iloc[:half]
    new = out.iloc[half:]
    new = new[new["accommodates"] >= 3]  # имитация сдвига: в новых данных больше крупных квартир

    out_dir = Path("data")
    out_dir.mkdir(exist_ok=True)
    base.to_csv(out_dir / "predictions_base.csv", index=False)
    new.to_csv(out_dir / "predictions_new.csv", index=False)
    print(f"base: {len(base)} rows, new: {len(new)} rows -> {out_dir}/")


if __name__ == "__main__":
    main()
