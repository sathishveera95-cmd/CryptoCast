import tensorflow as tf

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint
)


class ModelTrainer:

    def train(
        self,
        model,
        X_train,
        y_train,
        model_path
    ):

        callbacks = [

            EarlyStopping(
                monitor="val_loss",
                patience=5,
                restore_best_weights=True
            ),

            ModelCheckpoint(
                filepath=model_path,
                monitor="val_loss",
                save_best_only=True
            )

        ]

        history = model.fit(

            X_train,
            y_train,

            validation_split=0.2,

            epochs=50,

            batch_size=32,

            callbacks=callbacks,

            verbose=1

        )

        return history