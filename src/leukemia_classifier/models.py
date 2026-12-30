"""Binary CNN and transfer-learning model factories."""

from tensorflow import keras
from tensorflow.keras import applications, layers


MODEL_NAMES = ("cnn", "vgg16", "mobilenetv2", "resnet50", "xception")

_BACKBONES = {
    "vgg16": (applications.VGG16, applications.vgg16.preprocess_input),
    "mobilenetv2": (
        applications.MobileNetV2,
        applications.mobilenet_v2.preprocess_input,
    ),
    "resnet50": (applications.ResNet50, applications.resnet.preprocess_input),
    "xception": (applications.Xception, applications.xception.preprocess_input),
}


def build_model(
    model_name: str,
    image_size: int = 224,
    learning_rate: float = 1e-4,
):
    """Build and compile a binary classifier and return its input preprocessor."""
    model_name = model_name.lower()
    if model_name not in MODEL_NAMES:
        raise ValueError(
            f"Unknown model {model_name!r}; choose one of: {', '.join(MODEL_NAMES)}."
        )

    input_shape = (image_size, image_size, 3)
    preprocessing_function = None
    inputs = keras.Input(shape=input_shape)

    if model_name == "cnn":
        x = inputs
        for filters in (32, 64, 128):
            x = layers.Conv2D(filters, 3, activation="relu", padding="same")(x)
            x = layers.BatchNormalization()(x)
            x = layers.MaxPooling2D()(x)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(128, activation="relu")(x)
        x = layers.Dropout(0.5)(x)
    else:
        backbone_factory, preprocessing_function = _BACKBONES[model_name]
        backbone = backbone_factory(
            weights="imagenet",
            include_top=False,
            input_shape=input_shape,
        )
        backbone.trainable = False
        x = backbone(inputs, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(128, activation="relu")(x)
        x = layers.Dropout(0.5)(x)

    outputs = layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model(inputs=inputs, outputs=outputs, name=f"{model_name}_classifier")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model, preprocessing_function
