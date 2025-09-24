import cv2
import numpy as np
import os
from skimage.feature import greycomatrix, greycoprops

# Parameter GLCM
distances = [1]
angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]

# Fungsi ekstraksi fitur GLCM
def extract_glcm_features(image):
    glcm = greycomatrix(image, distances, angles, 256, symmetric=True, normed=True)
    contrast = greycoprops(glcm, 'contrast').mean()
    dissimilarity = greycoprops(glcm, 'dissimilarity').mean()
    energy = greycoprops(glcm, 'energy').mean()
    correlation = greycoprops(glcm, 'correlation').mean()
    entropy = -np.sum(glcm * np.log2(glcm + (glcm == 0)))
    return [contrast, dissimilarity, energy, correlation, entropy]

# Fungsi untuk load dataset dan ekstraksi semua gambar
def load_dataset(dataset_path="dataset/daging"):
    X, y = [], []
    for label in os.listdir(dataset_path):
        folder = os.path.join(dataset_path, label)
        if not os.path.isdir(folder):
            continue
        for file in os.listdir(folder):
            img_path = os.path.join(folder, file)
            img = cv2.imread(img_path)
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            resized = cv2.resize(gray, (256, 384))
            features = extract_glcm_features(resized)
            X.append(features)
            y.append(label)
    return np.array(X), np.array(y)
