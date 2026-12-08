import io
import os

import boto3
import pandas as pd
from dotenv import load_dotenv

load_dotenv()  # локально берёт переменные из .env; в Docker их передаёт compose

NUM_FEATURES = ["latitude", "longitude", "accommodates", "bedrooms", "beds"]
CAT_FEATURES = ["neighbourhood_cleansed", "room_type"]
TARGET = "price"


def read_csv_from_s3(bucket: str | None = None, key: str | None = None) -> pd.DataFrame:
    bucket = bucket or os.environ["S3_BUCKET"]
    key = key or os.environ["S3_KEY"]
    s3 = boto3.client("s3", endpoint_url=os.getenv("S3_ENDPOINT_URL"))
    obj = s3.get_object(Bucket=bucket, Key=key)
    return pd.read_csv(io.BytesIO(obj["Body"].read()))


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if df[TARGET].dtype == object:  # цена может быть строкой вида "$1,200.00"
        df[TARGET] = df[TARGET].str.replace(r"[$,]", "", regex=True).astype(float)
    df = df.dropna(subset=[TARGET])
    df = df[(df[TARGET] > 0) & (df[TARGET] < 1000)]  # убираем явные выбросы
    return df