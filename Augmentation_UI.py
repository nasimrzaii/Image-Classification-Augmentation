import warnings
warnings.filterwarnings('ignore')

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np
import cv2
from keras.models import load_model

# load trained model
model = load_model("Final_model.keras")

classes = [
    "206","bird","carpet","cat","cellphone",
    "dog","fish","horse","labtop","perfume","sheap"
]

def open_image():
    file_path = filedialog.askopenfilename(
        title="Select Image",
        filetypes=[("Image Files", "*.jpg *.png *.jpeg")]
    )

    if not file_path:
        return

    img = cv2.imread(file_path)
    if img is None:
        messagebox.showerror("Error","Image could not be loaded")
        return

    # prediction
    image = cv2.resize(img,(64,64))
    image = image.astype("float32")/255.0
    image = np.expand_dims(image,axis=0)

    prediction = model.predict(image)
    predicted_class = np.argmax(prediction)
    confidence = np.max(prediction)*100

    result = classes[predicted_class]

    result_label.config(
        text=f"Prediction: {result}\nConfidence: {confidence:.2f}%"
    )

    # show image in UI
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)
    img_pil = img_pil.resize((250,250))
    img_tk = ImageTk.PhotoImage(img_pil)

    image_panel.config(image=img_tk)
    image_panel.image = img_tk


# UI window
root = tk.Tk()
root.title("Image Classification System")
root.geometry("600x500")
root.configure(bg="#2b2b2b")

title = tk.Label(
    root,
    text="Image Classification",
    font=("Arial",22,"bold"),
    bg="#2b2b2b",
    fg="white"
)
title.pack(pady=20)

btn = tk.Button(
    root,
    text="Select Image",
    command=open_image,
    font=("Arial",14),
    bg="#4CAF50",
    fg="white",
    width=15,
    height=2
)
btn.pack(pady=10)

image_panel = tk.Label(root,bg="#2b2b2b")
image_panel.pack(pady=20)

result_label = tk.Label(
    root,
    text="Prediction will appear here",
    font=("Arial",16),
    bg="#2b2b2b",
    fg="white"
)
result_label.pack(pady=20)

root.mainloop()
