import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)


class ModelEvaluator:

    def evaluate(self, model, X_test, y_test, model_name="CNN", horizon="1 Day"):

        predictions = model.predict(X_test, verbose=0)

        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        mape = np.mean(
            np.abs((y_test - predictions) / (y_test + 1e-8))
        ) * 100

        results = pd.DataFrame({
            "Model": [model_name],
            "Horizon": [horizon],
            "MAE": [mae],
            "RMSE": [rmse],
            "MAPE": [mape]
        })

        report_path = "../reports/model_results.csv"

        if os.path.exists(report_path):

                existing = pd.read_csv(report_path)

                # Remove existing entry for same model & horizon
                existing = existing[
                    ~(
                        (existing["Model"] == model_name) &
                        (existing["Horizon"] == horizon)
                    )
                ]

                results = pd.concat(
                    [existing, results],
                    ignore_index=True
                )

        results.to_csv(report_path, index=False)

        return results, predictions

    def plot_loss(self, history, model_name="Model"):

        plt.figure(figsize=(10,5))

        plt.plot(history.history["loss"], label="Training Loss")
        plt.plot(history.history["val_loss"], label="Validation Loss")

        plt.title(f"{model_name} Training History")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")

        plt.legend()
        plt.grid(True)

        plt.show()

    def plot_predictions(self, y_test, predictions, n=200):

        plt.figure(figsize=(15,5))

        plt.plot(y_test[:n], label="Actual")
        plt.plot(predictions[:n], label="Predicted")

        plt.title("Actual vs Predicted")
        plt.xlabel("Time")
        plt.ylabel("Scaled Price")

        plt.legend()
        plt.grid(True)

        plt.show()
    
    
