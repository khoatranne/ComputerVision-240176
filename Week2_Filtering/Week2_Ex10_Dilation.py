
import cv2
import numpy as np

class DilationProcessor:
    def __init__(self):
        pass

    def apply_filter(self, img):
        if img is None:
            return None
            
        kernel = np.ones((5,5), np.uint8)
        dilation = cv2.dilate(img, kernel, iterations=1)
        return dilation
