import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import joblib

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import joblib


class DataPreprocessor:

    def __init__(self):
        self.scaler = MinMaxScaler()

    def clean_numeric_columns(self, df):
        numeric_cols = ["Price", "Open", "High", "Low"]

        for col in numeric_cols:
            df[col] = (
                df[col]
                .astype(str)
                .str.replace(",", "", regex=False)
                .str.strip()
            )

            df[col] = pd.to_numeric(df[col], errors="coerce")

        return df

    def convert_volume(self, value):

        if pd.isna(value):
            return np.nan

        value = str(value).replace(",", "").strip()

        if value == "-" or value == "":
            return np.nan

        multiplier = 1

        if value.endswith("K"):
            multiplier = 1_000
            value = value[:-1]

        elif value.endswith("M"):
            multiplier = 1_000_000
            value = value[:-1]

        elif value.endswith("B"):
            multiplier = 1_000_000_000
            value = value[:-1]

        return float(value) * multiplier

    def clean_volume(self, df):

        df["Vol."] = df["Vol."].apply(self.convert_volume)

        return df

    def clean_change(self, df):

        df["Change %"] = (
            df["Change %"]
            .astype(str)
            .str.replace("%", "", regex=False)
            .str.strip()
        )

        df["Change %"] = pd.to_numeric(
            df["Change %"],
            errors="coerce"
        )

        return df

    def handle_missing(self, df):

        df.ffill(inplace=True)
        df.bfill(inplace=True)

        return df

    def scale_features(self, df):

        # Select all numeric columns
        feature_cols = df.select_dtypes(include=["number"]).columns.tolist()

        print("Scaling these columns:")
        print(feature_cols)

        # Scale all numeric features
        df[feature_cols] = self.scaler.fit_transform(df[feature_cols])

        # Save scaler
        joblib.dump(self.scaler, "../scaler/scaler.pkl")

        return df

    def preprocess(self, df):

        df = self.clean_numeric_columns(df)

        df = self.clean_volume(df)

        df = self.clean_change(df)

        df = self.handle_missing(df)

        return df