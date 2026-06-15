import os
import glob
import random
import cv2
import numpy as np

base_path = "data set"
output_folder = "New_DataSet"

folders = [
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

count_of_images = 2000

os.makedirs(output_folder, exist_ok=True)

for folder in folders:
    save_folder = os.path.join(
        output_folder,
        folder
    )

    os.makedirs(
        save_folder,
        exist_ok=True
    )


def rotate_image(img, angle):
    h, w = img.shape[:2]

    center = (
        w // 2,
        h // 2
    )

    matrix = cv2.getRotationMatrix2D(
        center,
        angle,
        1
    )

    return cv2.warpAffine(
        img,
        matrix,
        (w, h),
        borderMode=cv2.BORDER_REFLECT
    )


def flip_image(img):
    return cv2.flip(img, 1)


def brightness_image(img):
    hsv = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2HSV
    )

    hsv = hsv.astype(np.float32)

    factor = random.uniform(
        0.7,
        1.3
    )

    hsv[:, :, 2] *= factor

    hsv[:, :, 2] = np.clip(
        hsv[:, :, 2],
        0,
        255
    )

    hsv = hsv.astype(np.uint8)

    return cv2.cvtColor(
        hsv,
        cv2.COLOR_HSV2BGR
    )


def noise_image(img):
    noise = np.random.normal(
        0,
        25,
        img.shape
    )

    noisy = img + noise

    noisy = np.clip(
        noisy,
        0,
        255
    )

    return noisy.astype(np.uint8)


def blur_image(img):
    return cv2.GaussianBlur(
        img,
        (3, 3),
        0
    )


def augment_image(img):
    images = []

    for angle in [
        -20,
        -10,
        10,
        20
    ]:
        images.append(
            rotate_image(
                img,
                angle
            )
        )

    images.append(
        flip_image(img)
    )

    images.append(
        brightness_image(img)
    )

    images.append(
        noise_image(img)
    )

    images.append(
        blur_image(img)
    )

    return images


for folder in folders:

    print("\n====================")
    print("Class:", folder)

    class_path = os.path.join(
        base_path,
        folder
    )

    if not os.path.exists(class_path):
        print("Folder Not Found")

        continue

    subfolders = [
        f for f in os.listdir(class_path)
        if os.path.isdir(
            os.path.join(
                class_path,
                f
            )
        )
    ]

    if len(subfolders) == 0:
        print("No Subfolder Found")

        continue

    image_folder = os.path.join(
        class_path,
        subfolders[0]
    )

    print("Image Folder:", image_folder)

    image_files = glob.glob(
        os.path.join(
            image_folder,
            "*.*"
        )
    )

    print("Images Found:", len(image_files))

    if len(image_files) == 0:
        continue

    original_images = []

    for file in image_files:

        img = cv2.imread(file)

        if img is None:
            continue

        img = cv2.resize(
            img,
            (64, 64)
        )

        original_images.append(img)

    print(
        "Valid Images:",
        len(original_images)
    )

    save_folder = os.path.join(
        output_folder,
        folder
    )

    counter = 0

    for img in original_images:
        cv2.imwrite(
            os.path.join(
                save_folder,
                f"{folder}_{counter}.jpg"
            ),
            img
        )

        counter += 1

    while counter < count_of_images:

        image = random.choice(
            original_images
        )

        aug_images = augment_image(
            image
        )

        for aug in aug_images:

            if counter >= count_of_images:
                break

            cv2.imwrite(
                os.path.join(
                    save_folder,
                    f"{folder}_{counter}.jpg"
                ),
                aug
            )

            counter += 1

    print(
        f"Saved {counter} Images"
    )

print("Done")