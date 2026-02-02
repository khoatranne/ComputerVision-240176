from flask import Flask, render_template, Response, request, jsonify
import cv2
import threading
import time
import base64

import numpy as np
import os
from process import ImageProcessor
from camera import VideoCamera
app = Flask(__name__)


# initialize two camera handlers (two columns)
cameras = {
    1: VideoCamera(),
    2: VideoCamera()
}

# --- Routes ---
@app.route('/')
def index():
    return render_template('index.html')

def mjpeg_generator(cam_id):
    cam = cameras.get(cam_id)
    if cam is None:
        return
    boundary = b'--frame'
    while True:
        frame_bytes = cam.get_frame_jpeg()
        if frame_bytes:
            yield b'%s\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n%s\r\n' % (boundary, len(frame_bytes), frame_bytes)
        else:
            # serve a small blank JPEG fallback so client doesn't break
            blank = create_blank_jpeg()
            yield b'%s\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n%s\r\n' % (boundary, len(blank), blank)
        time.sleep(0.04)

def create_blank_jpeg():
    # create gray placeholder
    img = 128 * np.ones((240, 320, 3), dtype=np.uint8)
    ret, jpeg = cv2.imencode('.jpg', img)
    return jpeg.tobytes() if ret else b''

def create_export_card(image, process_time_ms):
    """
    Create a card-style image with title, image, and process time footer.
    Mimics the UI appearance for export.
    """
    h, w = image.shape[:2]
    header_h = 40
    footer_h = 30
    
    # Create canvas (filled with off-white #f8f9fb ~ (251, 249, 248) in BGR)
    # Ensure canvas is at least wide enough for text
    canvas_w = max(w, 400)
    canvas_h = h + header_h + footer_h
    
    canvas = np.full((canvas_h, canvas_w, 3), (251, 249, 248), dtype=np.uint8)
    
    # Center image
    x_off = (canvas_w - w) // 2
    y_off = header_h
    
    if len(image.shape) == 2:
        paste_img = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        paste_img = image
        
    canvas[y_off:y_off+h, x_off:x_off+w] = paste_img
    
    # Draw Text
    font = cv2.FONT_HERSHEY_DUPLEX
    # Title
    cv2.putText(canvas, "Fragment (processed)", (10, 25), font, 0.6, (60, 60, 60), 1, cv2.LINE_AA)
    # Footer
    cv2.putText(canvas, f"Process time: {process_time_ms:.2f} ms", (10, canvas_h - 10), font, 0.5, (60, 60, 60), 1, cv2.LINE_AA)
    
    return canvas


@app.route('/video_feed/<int:cam_id>')
def video_feed(cam_id):
    # returns multipart mjpeg stream
    return Response(mjpeg_generator(cam_id),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/set_source', methods=['POST'])
def set_source():
    # payload: { cam_id: int, source: str }
    data = request.get_json()
    cam_id = int(data.get('cam_id'))
    source = data.get('source', '').strip()
    if cam_id not in cameras:
        return jsonify({'ok': False, 'error': 'invalid cam_id'}), 400
    if source == '':
        # stop camera if empty
        cameras[cam_id].stop()
        return jsonify({'ok': True, 'msg': 'stopped'})
    try:
        cameras[cam_id].start(source)
        return jsonify({'ok': True})
    except Exception as e:
        return jsonify({'ok': False, 'error': str(e)}), 500

@app.route('/capture', methods=['POST'])
def capture():
    """
    Capture image from camera and process it
    
    Payload: { cam_id: int, step: str (optional) }
    
    Step options:
        - 'preprocess': Step 2 - Grayscale, Gaussian, Edge Detection
        - 'segment': Step 3 - Color segmentation, Morphology
        - 'calibrate': Step 4 - Calibration and perspective correction
        - 'roi': Step 5 - Feature detection and ROI extraction
        - 'motion': Step 6 - Motion detection
        - 'track': Step 7 - Object tracking
        - 'license_plate': Steps 8-9 - License plate detection & OCR
        - 'all': Complete pipeline (default)
    """
    data = request.get_json()

    cam_id = int(data.get('cam_id'))
    filter_type = data.get('filter_type', 'none')
    export_enabled = data.get('export', False)
    
    if cam_id not in cameras:
        return jsonify({'ok': False, 'error': 'invalid cam_id'}), 400
    
    cam = cameras[cam_id]
    frame = cam.get_frame_bgr()
    if frame is None:
        return jsonify({'ok': False, 'error': 'no frame yet'}), 400

    # Convert BGR -> JPEG base64 for immediate display (original image)
    ret, jpg = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ret:
        return jsonify({'ok': False, 'error': 'encode_failed'}), 500
    raw = jpg.tobytes()
    b64 = base64.b64encode(raw).decode('utf-8')
    data_uri = 'data:image/jpeg;base64,' + b64

    # Process image using ImageProcessor
    try:
        processor = ImageProcessor()
        processed, results, process_time_ms = processor.process_frame(frame, filter_type=filter_type)
        
        # Expert logic: Save card if requested
        if export_enabled:
            try:
                card = create_export_card(processed, process_time_ms)
                
                # Create subfolder based on filter name
                save_dir = os.path.join("CapturedImage", filter_type)
                if not os.path.exists(save_dir):
                    os.makedirs(save_dir)
                
                # Determine next shot number
                # Looking for files with pattern: filtername_shotnumber_*.jpg
                existing_files = os.listdir(save_dir)
                max_shot = 0
                prefix = f"{filter_type}_"
                for f in existing_files:
                    if f.startswith(prefix) and f.endswith(".jpg"):
                        # expected format: filter_shot_time.jpg
                        parts = f.split('_')
                        if len(parts) >= 2:
                            # parts[0] is filter, parts[1] is shot number
                            try:
                                shot_num = int(parts[1])
                                if shot_num > max_shot:
                                    max_shot = shot_num
                            except ValueError:
                                continue
                
                shot_number = max_shot + 1
                
                # Filename: filtername_shotnumber_processingtimems.jpg
                # Example: gaussian_1_25.40.jpg
                fname = f"{filter_type}_{shot_number}_{process_time_ms:.2f}.jpg"
                
                full_path = os.path.join(save_dir, fname)
                cv2.imwrite(full_path, card)
                print(f"Exported image to {full_path}")
            except Exception as e:
                print(f"Export validation failed: {e}")

        # Convert processed image to base64
        ret2, jpg2 = cv2.imencode('.jpg', processed, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ret2:
            return jsonify({'ok': False, 'error': 'processed_encode_failed'}), 500
        raw2 = jpg2.tobytes()
        b642 = base64.b64encode(raw2).decode('utf-8')
        processed_uri = 'data:image/jpeg;base64,' + b642
        
        return jsonify({
            'ok': True, 
            'image': data_uri, 
            'processed': processed_uri, 
            'process_time_ms': round(process_time_ms, 2),
            'results': results,  # Additional processing results
            'step': "all"
        })
    except Exception as e:
        return jsonify({'ok': False, 'error': f'Processing failed: {str(e)}'}), 500

if __name__ == '__main__':
    # debug mode off in production
    app.run(host='0.0.0.0', port=5000, threaded=True)
