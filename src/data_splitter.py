import numpy as np


class TimeSeriesSplitter:

    def __init__(self, train_ratio=0.8):
        self.train_ratio = train_ratio

    def split(self, X, y):

        split_index = int(len(X) * self.train_ratio)

        X_train = X[:split_index]
        X_test = X[split_index:]

        y_train = y[:split_index]
        y_test = y[split_index:]

        return X_train, X_test, y_train, y_test