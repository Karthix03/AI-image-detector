import cv2
import numpy as np

def analyze_noise(image_path):
    img = cv2.imread(image_path, 0)
    variance = np.var(img)
    return min(variance/100,100)
                  