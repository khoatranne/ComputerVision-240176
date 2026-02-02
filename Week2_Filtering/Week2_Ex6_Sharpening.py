
import cv2
import numpy as np

class SharpeningProcessor:
    def __init__(self):
        pass

    def apply_filter(self, img):
        if img is None:
            return None
            
        # Create the sharpening kernel
        kernel = np.array([[-1, -1, -1], 
                           [-1, 9, -1], 
                           [-1, -1, -1]])
        
        sharpened = cv2.filter2D(img, -1, kernel)
        return sharpened
