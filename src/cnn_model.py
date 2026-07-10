import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv1D,
    MaxPooling1D,
    GlobalAveragePooling1D,
    Dense,
    Dropout
)

from tensorflow.keras.regularizers import l2


class CNNModel:

    def __init__(self, input_shape, output_size):

        self.input_shape = input_shape
        self.output_size = output_size

    def build_model(self):

        model = Sequential([

            Conv1D(
                filters=32,
                kernel_size=3,
                activation="relu",
                kernel_regularizer=l2(0.001),
                input_shape=self.input_shape
            ),

            MaxPooling1D(pool_size=2),

            Conv1D(
                filters=64,
                kernel_size=3,
                activation="relu",
                kernel_regularizer=l2(0.001)
            ),

            GlobalAveragePooling1D(),

            Dense(
                32,
                activation="relu",
                kernel_regularizer=l2(0.001)
            ),

            Dropout(0.4),

            Dense(self.output_size)

        ])

        optimizer = tf.keras.optimizers.Adam(
            learning_rate=0.0005
        )

        model.compile(
            optimizer=optimizer,
            loss="mse",
            metrics=["mae"]
        )

        return model