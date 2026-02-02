
import cv2

class ThresholdingProcessor:
    def __init__(self):
        pass

    def apply_filter(self, img):
        if img is None:
            return None
            
        if len(img.shape) == 3:
             gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
             gray = img
             
        # Binary thresholding
        _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        return thresh
