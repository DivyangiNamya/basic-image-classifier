import cv2
import numpy as np
import joblib

# Load model
model = joblib.load("cat_dog_model.pkl")

# Image path
img_path = "test.jpg"

# Read image
img = cv2.imread(img_path)

# Resize image
img = cv2.resize(img, (100, 100))

# Convert to grayscale
img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Flatten image
img = img.flatten()

# Convert to array
img = np.array(img)

# Reshape image
img = img.reshape(1, -1)

# Prediction
prediction = model.predict(img)

# Output
if prediction[0] == 0:
    print("Prediction: Cat 🐱")
else:
    print("Prediction: Dog 🐶")