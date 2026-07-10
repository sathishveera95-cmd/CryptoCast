import tensorflow as tf

from tensorflow.keras.layers import (
    Input,
    Dense,
    Dropout,
    LayerNormalization,
    MultiHeadAttention,
    GlobalAveragePooling1D
)

from tensorflow.keras.models import Model

from tensorflow.keras.regularizers import l2


class TransformerModel:

    def __init__(self, input_shape, output_size):

        self.input_shape = input_shape
        self.output_size = output_size

    def build_model(self):

        inputs = Input(shape=self.input_shape)

        # Self Attention
        attention = MultiHeadAttention(
            num_heads=4,
            key_dim=16
        )(inputs, inputs)

        x = LayerNormalization()(inputs + attention)

        x = Dense(
            64,
            activation="relu",
            kernel_regularizer=l2(0.001)
        )(x)

        x = Dropout(0.3)(x)

        x = GlobalAveragePooling1D()(x)

        outputs = Dense(self.output_size)(x)

        model = Model(inputs, outputs)

        optimizer = tf.keras.optimizers.Adam(
            learning_rate=0.0005
        )

        model.compile(
            optimizer=optimizer,
            loss="mse",
            metrics=["mae"]
        )

        return model