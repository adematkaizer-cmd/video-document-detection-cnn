from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
import cv2
import numpy as np
from ultralytics import YOLO
import tempfile
import os

app = FastAPI()

model = YOLO('yolov8n.pt')

@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp:
        tmp.write(await file.read())
        video_path = tmp.name
    
    cap = cv2.VideoCapture(video_path)
    results = []
    frame_idx = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        detections = model(frame)[0]
        for box in detections.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            results.append({
                'frame': frame_idx,
                'bbox': [x1, y1, x2, y2],
                'confidence': float(box.conf[0])
            })
        frame_idx += 1
    
    cap.release()
    os.unlink(video_path)
    return {"detections": results}

@app.get("/", response_class=HTMLResponse)
async def root():
    return """
    <h1>Видеодетекция документов</h1>
    <input type="file" id="video" accept="video/*">
    <button onclick="upload()">Анализировать</button>
    <div id="result"></div>
    <script>
    async function upload() {
        const file = document.getElementById('video').files[0];
        const formData = new FormData();
        formData.append('file', file);
        const res = await fetch('/detect', {method: 'POST', body: formData});
        const data = await res.json();
        document.getElementById('result').innerHTML = '<pre>' + JSON.stringify(data, null, 2) + '</pre>';
    }
    </script>
    """

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)