import os
import io
import time
import json
import logging
from flask import Flask, request, jsonify
from dotenv import load_dotenv
from PIL import Image
import numpy as np
import joblib
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1

load_dotenv('.env')

app = Flask(__name__)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Running on device: {device}")

    mtcnn = MTCNN(image_size=160, margin=14, min_face_size=20, device=device)
    resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)
    model = joblib.load(os.getenv('MODEL_PATH'))
    scaler = joblib.load(os.getenv('SCALER_PATH'))
    
    logger.info("Models loaded successfully.")
except Exception as e:
    logger.error(f"Error loading models: {e}")
    exit()

THRESHOLD = float(os.getenv('THRESHOLD', 0.75))
MAX_SIZE_MB = int(os.getenv('MAX_MB', 5))
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/healthz', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({"status": "ok"}), 200

@app.route('/verify', methods=['POST'])
def verify_identity():
    """Verify identity based on an uploaded image."""
    start_time = time.time()

    if 'image' not in request.files:
        return jsonify({"error": "No image file provided"}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    if not file or not allowed_file(file.filename):
        return jsonify({"error": "Invalid file type. Only image/jpeg or image/png allowed"}), 400
        
    if len(file.read()) > MAX_SIZE_MB * 1024 * 1024:
        return jsonify({"error": f"File size exceeds {MAX_SIZE_MB}MB limit"}), 413
    file.seek(0)

    try:
        img = Image.open(io.BytesIO(file.read())).convert('RGB')
        face_tensor = mtcnn(img)
        if face_tensor is None:
            return jsonify({"error": "No face detected in the image"}), 400

        face_tensor = face_tensor.unsqueeze(0).to(device)
        with torch.no_grad():
            embedding = resnet(face_tensor).cpu().numpy()

        embedding_scaled = scaler.transform(embedding)
        score = model.predict_proba(embedding_scaled)[0][1]
        is_me = bool(score >= THRESHOLD)

        timing_ms = (time.time() - start_time) * 1000
        response_data = {
            "model_version": "me-verifier-v1",
            "is_me": is_me,
            "score": round(float(score), 4),
            "threshold": THRESHOLD,
            "timing_ms": round(timing_ms, 2)
        }
        
        log_data = response_data.copy()
        log_data['filename'] = file.filename
        logger.info(json.dumps(log_data))
        
        return jsonify(response_data), 200

    except Exception as e:
        logger.error(f"An error occurred during verification: {e}")
        return jsonify({"error": "Internal server error"}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.getenv('PORT', 5000)), debug=True)