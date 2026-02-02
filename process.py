import time
import cv2
import numpy as np
import os
from Week1_Capturering.Week1_captureSaveImg import CaptureSaveImgProcessor
from Week2_Filtering.Week2_Ex1_Grayscale import GrayscaleProcessor
from Week2_Filtering.Week2_Ex2_Gaussian import GaussianProcessor
from Week2_Filtering.Week2_Ex3_Median import MedianBlurProcessor
from Week2_Filtering.Week2_Ex4_Sobel import SobelProcessor
from Week2_Filtering.Week2_Ex5_Laplacian import LaplacianProcessor
from Week2_Filtering.Week2_Ex6_Sharpening import SharpeningProcessor
from Week2_Filtering.Week2_Ex7_Bilateral import BilateralProcessor
from Week2_Filtering.Week2_Ex8_Thresholding import ThresholdingProcessor
from Week2_Filtering.Week2_Ex9_Erosion import ErosionProcessor
from Week2_Filtering.Week2_Ex10_Dilation import DilationProcessor


class ImageProcessor:
    """
    Class for processing images from camera feed
    Implements computer vision techniques from ProjectProgress.txt
    """
    
    def __init__(self):
        """Initialize image processor with calibration parameters"""
        self.camera_matrix = None  # Camera calibration matrix
        self.dist_coeffs = None    # Distortion coefficients
        self.homography_matrix = None  # Homography transformation matrix
        self.previous_frame = None  # For motion detection
        self.tracked_objects = []   # For object tracking
        pass
    
    
    # =============================================================================
    # STEP 10: SYSTEM INTEGRATION (Week 14)
    # Topic: All Course Concepts
    # =============================================================================
    
    def process_frame(self, bgr_img, filter_type='none'):


        if bgr_img is None:
            raise ValueError("Input frame is None")
        
        start_time = time.perf_counter()
        results = {}
        
        saveImg = CaptureSaveImgProcessor()
        # Save original
        step1_image = saveImg.capture_and_save_image(bgr_img, "test_capture.bmp") 
        
        processed_img = bgr_img

        if filter_type == 'grayscale':
            p = GrayscaleProcessor()
            processed_img = p.convert_to_grayscale(bgr_img)
        elif filter_type == 'gaussian':
            p = GaussianProcessor()
            processed_img = p.apply_gaussian_filter(bgr_img)
        elif filter_type == 'median':
            p = MedianBlurProcessor()
            processed_img = p.apply_filter(bgr_img)
        elif filter_type == 'sobel':
            p = SobelProcessor()
            processed_img = p.apply_filter(bgr_img)
        elif filter_type == 'laplacian':
            p = LaplacianProcessor()
            processed_img = p.apply_filter(bgr_img)
        elif filter_type == 'sharpening':
            p = SharpeningProcessor()
            processed_img = p.apply_filter(bgr_img)
        elif filter_type == 'bilateral':
            p = BilateralProcessor()
            processed_img = p.apply_filter(bgr_img)
        elif filter_type == 'thresholding':
            p = ThresholdingProcessor()
            processed_img = p.apply_filter(bgr_img)
        elif filter_type == 'erosion':
            p = ErosionProcessor()
            processed_img = p.apply_filter(bgr_img)
        elif filter_type == 'dilation':
            p = DilationProcessor()
            processed_img = p.apply_filter(bgr_img)
        
        # Save processed
        if processed_img is not None:
             step3_image = saveImg.capture_and_save_image(processed_img, "processed_capture.bmp")
        
        process_time_ms = (time.perf_counter() - start_time) * 1000
        return processed_img, results, process_time_ms
    
    def visualize_results(self, bgr_img, results):
        """
        Visualize all processing results on image
        
        Args:
            bgr_img: Original image
            results: Dictionary of results from process_frame
            
        Returns:
            Annotated image
        """

        pass
