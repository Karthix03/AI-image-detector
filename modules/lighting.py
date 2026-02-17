import cv2
import numpy as np

def check_lighting(image_path):
    img = cv2.imread(image_path, 0)
    gradient = cv2.Laplacian(img, cv2.CV_64F).var()
    return min(gradient/100,100)
