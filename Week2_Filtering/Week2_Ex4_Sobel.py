
import cv2

class SobelProcessor:
    def __init__(self):
        pass

    def apply_filter(self, img):
        if img is None:
            return None
        # Sobel Edge Detection (X Direction)
        # Convert to grayscale usually first, but instructions say "Sobel Edge Detection"
        # We'll apply it on the image passed. If it's color, Sobel might work per channel or we should convert.
        # Usually edge detection is on grayscale.
        if len(img.shape) == 3:
             gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
             gray = img
             
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=5)
        # Convert back to uint8
        abs_sobelx = cv2.convertScaleAbs(sobelx)
        return abs_sobelx
