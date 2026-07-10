import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    SimpleRNN,
    Dense,
    Dropout
)

from tensorflow.keras.regularizers import l2


class RNNModel:

    def __init__(self, input_shape, output_size):

        self.input_shape = input_shape
        self.output_size = output_size

    def build_model(self):

        model = Sequential([

            SimpleRNN(
                units=64,
                activation="tanh",
                kernel_regularizer=l2(0.001),
                input_shape=self.input_shape
            ),

            Dropout(0.4),

            Dense(
                32,
                activation="relu",
                kernel_regularizer=l2(0.001)
            ),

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