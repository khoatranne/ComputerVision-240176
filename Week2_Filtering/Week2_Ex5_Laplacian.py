
import cv2

class LaplacianProcessor:
    def __init__(self):
        pass

    def apply_filter(self, img):
        if img is None:
            return None
            
        if len(img.shape) == 3:
             gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
             gray = img
             
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        abs_laplacian = cv2.convertScaleAbs(laplacian)
        return abs_laplacian
