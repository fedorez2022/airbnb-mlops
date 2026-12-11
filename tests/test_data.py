import io
from unittest.mock import MagicMock, patch

import pandas as pd

from src.data import clean_data, read_csv_from_s3


def test_read_csv_from_s3_uses_boto3(listings):
    csv_bytes = listings.to_csv(index=False).encode()
    fake_s3 = MagicMock()
    fake_s3.get_object.return_value = {"Body": io.BytesIO(csv_bytes)}

    with patch("src.data.boto3.client", return_value=fake_s3) as client:
        df = read_csv_from_s3(bucket="test-bucket", key="data/train.csv")

    client.assert_called_once()
    fake_s3.get_object.assert_called_once_with(Bucket="test-bucket", Key="data/train.csv")
    assert df.shape == listings.shape
    assert list(df.columns) == list(listings.columns)


def test_clean_data_parses_price_and_removes_outliers():
    raw = pd.DataFrame({
        "price": ["$100.00", "$1,200.00", None, "$0.00", "$250.50"],
        "room_type": ["Private room"] * 5,
    })
    result = clean_data(raw)

    assert result["price"].tolist() == [100.0, 250.5]  # >1000, 0 и пропуск удалены
    assert result["price"].dtype == "float64"
    assert raw["price"].iloc[0] == "$100.00"            # исходный DataFrame не изменён


def test_clean_data_keeps_numeric_price():
    raw = pd.DataFrame({"price": [80.0, 5000.0, 120.0]})
    assert clean_data(raw)["price"].tolist() == [80.0, 120.0]
