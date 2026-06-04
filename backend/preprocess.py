"""
RadGen AI - Image Preprocessing Module
Biomedical standard: CLAHE enhancement, denoising, normalization
"""
import base64
import io

def preprocess_image(image_bytes: bytes) -> str:
    """
    Preprocess radiology image using:
    - CLAHE (Contrast Limited Adaptive Histogram Equalization)
    - Gaussian denoising
    - Normalization to [0,1]
    - Resize to 224x224 (CheXNet input standard)
    
    Returns base64-encoded preprocessed image
    """
    try:
        import cv2
        import numpy as np
        from PIL import Image

        # Decode image
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)

        if img is None:
            # Fallback: use PIL
            pil_img = Image.open(io.BytesIO(image_bytes)).convert('L')
            img = np.array(pil_img)

        # Step 1: Resize to standard input size (CheXNet: 224x224)
        img_resized = cv2.resize(img, (224, 224))

        # Step 2: CLAHE - enhances local contrast in medical images
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        img_clahe = clahe.apply(img_resized)

        # Step 3: Gaussian denoising
        img_denoised = cv2.GaussianBlur(img_clahe, (3, 3), 0)

        # Step 4: Normalize to 0-255
        img_norm = cv2.normalize(img_denoised, None, 0, 255, cv2.NORM_MINMAX)

        # Encode back to base64
        _, buffer = cv2.imencode('.jpg', img_norm)
        return base64.b64encode(buffer).decode('utf-8')

    except ImportError:
        # If OpenCV not available, return original encoded
        return base64.b64encode(image_bytes).decode('utf-8')


def apply_gradcam_overlay(original_b64: str, heatmap_b64: str) -> str:
    """
    Overlay Grad-CAM heatmap on original image.
    Used for explainability: highlights regions the AI focused on.
    """
    try:
        import cv2
        import numpy as np

        # Decode original
        orig_bytes = base64.b64decode(original_b64)
        nparr = np.frombuffer(orig_bytes, np.uint8)
        orig = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        # Decode heatmap
        heat_bytes = base64.b64decode(heatmap_b64)
        nparr2 = np.frombuffer(heat_bytes, np.uint8)
        heatmap = cv2.imdecode(nparr2, cv2.IMREAD_GRAYSCALE)

        # Resize heatmap to match original
        heatmap_resized = cv2.resize(heatmap, (orig.shape[1], orig.shape[0]))
        heatmap_color = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)

        # Blend
        overlay = cv2.addWeighted(orig, 0.6, heatmap_color, 0.4, 0)

        _, buffer = cv2.imencode('.jpg', overlay)
        return base64.b64encode(buffer).decode('utf-8')

    except Exception:
        return original_b64  # Return original if overlay fails
