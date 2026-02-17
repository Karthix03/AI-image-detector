import cv2

def structural_check(image_path):
    img = cv2.imread(image_path)
    h, w, _ = img.shape
    if h < 200 or w < 200:
        return 70
    return 40
