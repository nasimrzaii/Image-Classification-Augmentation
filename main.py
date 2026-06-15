import glob
import os
import warnings

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import cv2
import numpy as np

from sklearn.model_selection import train_test_split
from keras import models, layers
from sklearn.preprocessing import LabelBinarizer




classes = [
    "206",
    "bird",
    "carpet",
    "cat",
    "cellphone",
    "dog",
    "fish",
    "horse",
    "labtop",
    "perfume",
    "sheap"
]





images = []
labels = []

for class_name in classes:

    image_files = glob.glob(
        f"New_DataSet/{class_name}/*.*"
    )

    for file in image_files:

        img = cv2.imread(file)

        if img is None:
            continue

        img = cv2.resize(img, (64,64))
        img = img.astype("float32") / 255.0

        images.append(img)

        labels.append(class_name)

images = np.array(images)

lb = LabelBinarizer()

labels = lb.fit_transform(labels)

print(lb.classes_)
print(labels.shape)


x_train, x_test, y_train, y_test = train_test_split(
    images,
    labels,
    test_size=0.2,
    random_state=42
)


cnn = models.Sequential([

    layers.Conv2D(
        32,
        (3, 3),
        activation="relu",
        padding="same",
        input_shape=(64, 64, 3)
    ),

    layers.BatchNormalization(),

    layers.MaxPooling2D(
        (2, 2)
    ),

    layers.Conv2D(
        64,
        (3, 3),
        activation="relu",
        padding="same"
    ),

    layers.BatchNormalization(),

    layers.MaxPooling2D(
        (2, 2)
    ),

    layers.Conv2D(
        128,
        (3, 3),
        activation="relu",
        padding="same"
    ),

    layers.BatchNormalization(),

    layers.MaxPooling2D(
        (2, 2)
    ),

    layers.Flatten(),

    layers.Dense(
        256,
        activation="relu"
    ),

    layers.Dropout(
        0.4
    ),

    layers.Dense(
        128,
        activation="relu"
    ),

    layers.Dropout(
        0.4
    ),

    layers.Dense(
        len(classes),
        activation="softmax"
    )

])



cnn.compile(optimizer="adam", loss="categorical_crossentropy",metrics=["accuracy"])

cnn.summary()

history = cnn.fit(
    x_train,
    y_train,
    validation_data=(
        x_test,
        y_test
    ),
    epochs=10,
    batch_size=32
)

cnn.save("Final_model.keras")

print("Model Saved Successfully")