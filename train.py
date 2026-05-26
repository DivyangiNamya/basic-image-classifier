import os
import cv2
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# Dataset paths
cat_path = "dataset/training_set/training_set/cats"
dog_path = "dataset/training_set/training_set/dogs"

# Lists
X = []
y = []

IMG_SIZE = 100

# Process cat images
for img_name in os.listdir(cat_path):

    img_path = os.path.join(cat_path, img_name)

    img = cv2.imread(img_path)

    if img is not None:

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        img = img.flatten()

        X.append(img)

        y.append(0)

# Process dog images
for img_name in os.listdir(dog_path):

    img_path = os.path.join(dog_path, img_name)

    img = cv2.imread(img_path)

    if img is not None:

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        img = img.flatten()

        X.append(img)

        y.append(1)

# Convert to arrays
X = np.array(X)
y = np.array(y)

print("Images processed successfully!")

print("X shape:", X.shape)
print("y shape:", y.shape)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

# Create model
model = SVC()

# Train model
print("Training model...")

model.fit(X_train, y_train)

print("Model training completed!")

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy * 100)

# Save model
import joblib

joblib.dump(model, "cat_dog_model.pkl")

print("Model saved successfully!")