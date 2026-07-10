import pandas as pd
import numpy as np


class FeatureEngineer:

    def create_daily_return(self, df):
        df["Daily_Return"] = df["Price"].pct_change()

        df["Daily_Return"] = (
            df["Daily_Return"]
            .replace([np.inf, -np.inf], np.nan)
        )
        return df

    def create_moving_average(self, df):
        df["MA7"] = df["Price"].rolling(window=7).mean()
        df["MA30"] = df["Price"].rolling(window=30).mean()
        return df

    def create_volatility(self, df):
        df["Volatility"] = df["Price"].rolling(window=7).std()
        return df

    def create_price_range(self, df):
        df["High_Low"] = df["High"] - df["Low"]
        df["Open_Close"] = df["Open"] - df["Price"]
        return df

    def create_lag_features(self, df):
        df["Lag_1"] = df["Price"].shift(1)
        df["Lag_3"] = df["Price"].shift(3)
        df["Lag_7"] = df["Price"].shift(7)
        return df

    def handle_nan(self, df):

        df = df.replace([np.inf, -np.inf], np.nan)

        df = df.dropna().reset_index(drop=True)

        return df

    def engineer_features(self, df):
        df = self.create_daily_return(df)
        df = self.create_moving_average(df)
        df = self.create_volatility(df)
        df = self.create_price_range(df)
        df = self.create_lag_features(df)
        df = self.handle_nan(df)
        return df
    
        df = df.dropna().reset_index(drop=True)