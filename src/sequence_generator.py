import numpy as np


class SequenceGenerator:

    def __init__(self, window_size=60):
        self.window_size = window_size

    def create_sequences(self, data, target_column, forecast_horizon=1):

        X = []
        y = []

        for i in range(len(data) - self.window_size - forecast_horizon + 1):

            X.append(
                data.iloc[
                    i : i + self.window_size
                ].values
            )

            y.append(
                data.iloc[
                    i + self.window_size :
                    i + self.window_size + forecast_horizon
                ][target_column].values
            )

        return np.array(X), np.array(y)