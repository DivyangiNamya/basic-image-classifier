import tkinter as tk
from tkinter import filedialog
from tkinter import Label

import cv2
import numpy as np
import joblib

# Load trained model
model = joblib.load("cat_dog_model.pkl")

IMG_SIZE = 100

# Function to predict image
def predict_image():

    # Open file dialog
    file_path = filedialog.askopenfilename()

    if file_path:

        # Read image
        img = cv2.imread(file_path)

        # Resize
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

        # Convert to grayscale
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Flatten
        img = img.flatten()

        # Convert to array
        img = np.array(img)

        # Reshape
        img = img.reshape(1, -1)

        # Prediction
        prediction = model.predict(img)

        # Show result
        if prediction[0] == 0:
            result_label.config(text="Prediction: Cat 🐱")
        else:
            result_label.config(text="Prediction: Dog 🐶")


# Main window
root = tk.Tk()

root.title("Cat vs Dog Classifier")

root.geometry("400x300")

# Heading
heading = Label(
    root,
    text="Cat vs Dog Image Classifier",
    font=("Arial", 16)
)

heading.pack(pady=20)

# Upload button
upload_button = tk.Button(
    root,
    text="Upload Image",
    command=predict_image,
    font=("Arial", 14)
)

upload_button.pack(pady=20)

# Result label
result_label = Label(
    root,
    text="Prediction will appear here",
    font=("Arial", 14)
)

result_label.pack(pady=20)

# Run GUI
root.mainloop()