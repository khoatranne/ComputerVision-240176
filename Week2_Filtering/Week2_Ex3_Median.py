
import cv2

class MedianBlurProcessor:
    def __init__(self):
        pass

    def apply_filter(self, img, ksize=5):
        if img is None:
            return None
        # ksize must be odd and greater than 1
        return cv2.medianBlur(img, ksize)
