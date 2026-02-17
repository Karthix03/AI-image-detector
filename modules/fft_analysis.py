import cv2
import numpy as np

def fft_analysis(image_path):
    img = cv2.imread(image_path, 0)
    f = np.fft.fft2(img)
    fshift = np.fft.fftshift(f)
    magnitude = 20*np.log(np.abs(fshift)+1)
    return min(np.mean(magnitude)/5,100)
