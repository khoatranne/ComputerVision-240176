
import cv2

class BilateralProcessor:
    def __init__(self):
        pass

    def apply_filter(self, img):
        if img is None:
            return None
            
        # d: Diameter of each pixel neighborhood
        # sigmaColor: Value of sigma in the color space
        # sigmaSpace: Value of sigma in the coordinate space
        bilateral = cv2.bilateralFilter(img, 9, 75, 75)
        return bilateral
