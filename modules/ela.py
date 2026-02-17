import cv2
import numpy as np

def perform_ela(image_path):
    img = cv2.imread(image_path)
    temp_filename = "temp.jpg"
    cv2.imwrite(temp_filename, img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    temp = cv2.imread(temp_filename)
    diff = cv2.absdiff(img, temp)
    score = np.mean(diff)
    return min(score,100)
