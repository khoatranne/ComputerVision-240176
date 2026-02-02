
import cv2
import numpy as np

class ErosionProcessor:
    def __init__(self):
        pass

    def apply_filter(self, img):
        if img is None:
            return None
            
        kernel = np.ones((5,5), np.uint8)
        erosion = cv2.erode(img, kernel, iterations=1)
        return erosion
