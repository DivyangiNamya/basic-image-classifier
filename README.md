# Basic Image Classification Model (Cats vs Dogs)

## Project Description
This project is a simple machine learning image classifier that identifies whether an image is a cat or a dog using Python, OpenCV, and Scikit-learn.

---

## Technologies Used
- Python
- NumPy
- OpenCV
- Scikit-learn
- Tkinter (GUI)

---

## Features
- Image preprocessing
- Grayscale conversion
- Image resizing
- SVM model training
- Custom image prediction
- GUI-based image upload and prediction

---

## Project Structure

```text
image-classifier/
│
├── dataset/
├── train.py
├── predict.py
├── gui.py
├── requirements.txt
├── README.md
```

---

## How to Run

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the Model

```bash
python train.py
```

### 3. Predict Using Terminal

Place a test image inside the project folder and update the image path in `predict.py`.

```bash
python predict.py
```

### 4. Run GUI Version

```bash
python gui.py
```

Upload an image and the application will predict whether it is a cat or a dog.

---

## Accuracy
- Approximate Accuracy: **63%**

---

## Note
Run `train.py` before running `predict.py` or `gui.py`.

---

## Author
Divyangi Namya