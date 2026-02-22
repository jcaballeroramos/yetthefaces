#!/usr/bin/env python3
"""
Face Detection & Recognition Research Tool
Artefacto - Yet The Faces v0.1
"""

import os
import sys

# Suppress TensorFlow warnings (TF se carga solo cuando se necesita)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'

import cv2
import numpy as np
import gradio as gr
from PIL import Image
from typing import Dict, List, Optional, Tuple
from io import BytesIO
import warnings
import threading
import time

warnings.filterwarnings('ignore')

VERSION = "0.1"

# ─────────────────────────────────────────────────────────────────────────────
# MODEL INFORMATION DATABASE
# ─────────────────────────────────────────────────────────────────────────────

DETECTOR_INFO = {
    "mtcnn": {
        "name": "MTCNN",
        "full_name": "Multi-task Cascaded Convolutional Networks",
        "year": 2016,
        "authors": "Zhang, K., Zhang, Z., Li, Z., & Qiao, Y.",
        "paper": "Joint Face Detection and Alignment using Multi-task Cascaded Convolutional Networks",
        "venue": "IEEE Signal Processing Letters",
        "architecture": "Cascade of 3 CNNs: P-Net (Proposal), R-Net (Refine), O-Net (Output)",
        "training_data": "WIDER FACE + CelebA",
        "accuracy": "94.4% on FDDB",
        "landmarks": "5 points (eyes, nose, mouth corners)",
        "description": "Arquitectura en cascada que detecta caras y landmarks simultaneamente. Cada etapa refina las detecciones de la anterior, logrando alta precision con eficiencia.",
        "pros": ["Detecta landmarks", "Buena precision", "Robusto a poses"],
        "cons": ["Mas lento que metodos single-shot", "Requiere TensorFlow"],
    },
    "retinaface": {
        "name": "RetinaFace",
        "full_name": "RetinaFace: Single-stage Dense Face Localisation",
        "year": 2019,
        "authors": "Deng, J., Guo, J., Ververas, E., Kotsia, I., & Zafeiriou, S.",
        "paper": "RetinaFace: Single-stage Dense Face Localisation in the Wild",
        "venue": "CVPR 2020",
        "architecture": "Single-stage detector con Feature Pyramid Network (FPN) + Context Modules",
        "training_data": "WIDER FACE",
        "accuracy": "96.9% on WIDER FACE (Hard)",
        "landmarks": "5 points",
        "description": "Detector single-shot que predice bounding boxes, landmarks y mascaras 3D simultaneamente. Usa multi-task learning para mejorar la deteccion.",
        "pros": ["Estado del arte", "Multi-task", "Landmarks precisos"],
        "cons": ["Modelo pesado", "Requiere GPU para tiempo real"],
    },
    "insightface": {
        "name": "InsightFace (SCRFD)",
        "full_name": "Sample and Computation Redistribution for Face Detection",
        "year": 2021,
        "authors": "Guo, J., Deng, J., Lattas, A., & Zafeiriou, S.",
        "paper": "Sample and Computation Redistribution for Efficient Face Detection",
        "venue": "ICLR 2022",
        "architecture": "Anchor-free detector con redistribucion de samples",
        "training_data": "WIDER FACE",
        "accuracy": "96.8% on WIDER FACE",
        "landmarks": "5 points (kps)",
        "description": "Optimizado para eficiencia, redistribuye computo entre etapas del detector. Parte del toolkit InsightFace que incluye reconocimiento. Proporciona age, gender y embedding.",
        "pros": ["Muy rapido", "Eficiente", "Incluye reconocimiento", "Age/Gender"],
        "cons": ["Requiere ONNX Runtime"],
    },
    "opencv_yunet": {
        "name": "YuNet",
        "full_name": "YuNet Face Detector",
        "year": 2023,
        "authors": "OpenCV Team (Wu, W., Peng, H.)",
        "paper": "YuNet: A Tiny Millisecond-level Face Detector",
        "venue": "Machine Vision and Applications",
        "architecture": "Lightweight CNN optimizado para edge devices",
        "training_data": "WIDER FACE",
        "accuracy": "93% on WIDER FACE",
        "landmarks": "5 points",
        "description": "Detector ultraligero disenado para dispositivos embebidos y edge computing. Solo 75KB de modelo con deteccion en milisegundos.",
        "pros": ["Extremadamente rapido", "Modelo tiny (75KB)", "Nativo OpenCV"],
        "cons": ["Menor precision que modelos grandes"],
    },
    "opencv_haar": {
        "name": "Haar Cascades",
        "full_name": "Haar Feature-based Cascade Classifiers",
        "year": 2001,
        "authors": "Viola, P. & Jones, M.",
        "paper": "Rapid Object Detection using a Boosted Cascade of Simple Features",
        "venue": "CVPR 2001",
        "architecture": "Cascade of weak classifiers con Haar-like features",
        "training_data": "Propietario (MIT + CMU datasets)",
        "accuracy": "~85% en condiciones controladas",
        "landmarks": "No",
        "description": "El detector de caras clasico que revoluciono la vision por computador. Usa features rectangulares simples y AdaBoost para clasificacion en cascada.",
        "pros": ["Muy rapido (CPU)", "Sin dependencias", "Historico"],
        "cons": ["Baja precision", "Sensible a rotacion", "Sin landmarks"],
    },
    "mediapipe": {
        "name": "MediaPipe Face",
        "full_name": "MediaPipe Face Detection",
        "year": 2019,
        "authors": "Google Research (Bazarevsky, V., et al.)",
        "paper": "BlazeFace: Sub-millisecond Neural Face Detection on Mobile GPUs",
        "venue": "CVPR Workshop 2019",
        "architecture": "BlazeFace - Single-shot detector optimizado para moviles",
        "training_data": "Propietario Google",
        "accuracy": "~96% en moviles",
        "landmarks": "6 keypoints",
        "description": "Detector de Google optimizado para moviles y web. Parte del framework MediaPipe para ML en tiempo real.",
        "pros": ["Muy rapido", "Cross-platform", "Optimizado movil"],
        "cons": ["Menor precision que SOTA", "Dependencia Google"],
    },
    "yoloface": {
        "name": "YOLOv10-Face",
        "full_name": "You Only Look Once v10 - Face",
        "year": 2024,
        "authors": "Comunidad Ultralytics",
        "paper": "Basado en YOLOv10 (Wang, A., et al.)",
        "venue": "arXiv 2024",
        "architecture": "YOLO architecture adaptada para deteccion facial",
        "training_data": "WIDER FACE + WiderFace-M",
        "accuracy": "~94% on WIDER FACE",
        "landmarks": "No (solo bbox)",
        "description": "Adaptacion del popular detector YOLO para caras. Hereda la velocidad de YOLO con fine-tuning especifico para rostros.",
        "pros": ["Muy rapido", "Arquitectura moderna", "Facil de usar"],
        "cons": ["Sin landmarks nativos", "Requiere modelo especifico"],
    },
}

RECOGNIZER_INFO = {
    "facenet": {
        "name": "FaceNet",
        "full_name": "FaceNet: A Unified Embedding for Face Recognition",
        "year": 2015,
        "authors": "Schroff, F., Kalenichenko, D., & Philbin, J. (Google)",
        "paper": "FaceNet: A Unified Embedding for Face Recognition and Clustering",
        "venue": "CVPR 2015",
        "architecture": "Inception-ResNet-v1 (pretrained VGGFace2)",
        "embedding_size": 512,
        "training_data": "VGGFace2 (3.31M images, 9131 identities)",
        "accuracy": "99.63% on LFW",
        "loss": "Triplet Loss",
        "description": "Modelo pionero que aprende embeddings directamente optimizados para verificacion facial. Usa triplet loss para que caras de la misma persona esten cerca en el espacio de embeddings.",
        "pros": ["Embeddings compactos", "Bien documentado", "PyTorch disponible"],
        "cons": ["Triplet loss dificil de entrenar", "Superado por ArcFace"],
    },
    "arcface": {
        "name": "ArcFace",
        "full_name": "ArcFace: Additive Angular Margin Loss",
        "year": 2019,
        "authors": "Deng, J., Guo, J., Xue, N., & Zafeiriou, S.",
        "paper": "ArcFace: Additive Angular Margin Loss for Deep Face Recognition",
        "venue": "CVPR 2019",
        "architecture": "ResNet-100 (buffalo_l model)",
        "embedding_size": 512,
        "training_data": "MS1MV2 (5.8M images, 85K identities)",
        "accuracy": "99.83% on LFW",
        "loss": "Additive Angular Margin Loss",
        "description": "Estado del arte en reconocimiento facial. Anade un margen angular aditivo al angulo entre el embedding y el peso del clasificador, mejorando la discriminacion.",
        "pros": ["Estado del arte", "Margen angular efectivo", "InsightFace toolkit"],
        "cons": ["Modelo grande", "Requiere ONNX Runtime"],
    },
    "sface": {
        "name": "SFace",
        "full_name": "SFace: Sigmoid-Constrained Hypersphere Loss",
        "year": 2021,
        "authors": "Zhong, Y., et al.",
        "paper": "SFace: Sigmoid-Constrained Hypersphere Loss for Robust Face Recognition",
        "venue": "IEEE TIP 2021",
        "architecture": "MobileFaceNet-like architecture",
        "embedding_size": 128,
        "training_data": "MS-Celeb-1M cleaned",
        "accuracy": "99.60% on LFW",
        "loss": "Sigmoid-Constrained Hypersphere Loss",
        "description": "Modelo ligero nativo de OpenCV. Usa una perdida que controla la distribucion de embeddings en una hiperesfera, logrando robustez con eficiencia.",
        "pros": ["Nativo OpenCV", "Muy rapido", "Sin dependencias extra"],
        "cons": ["Embedding pequeno (128D)", "Menos preciso que ArcFace"],
    },
    "deepface": {
        "name": "DeepFace (Meta)",
        "full_name": "DeepFace: Closing the Gap to Human-Level Performance",
        "year": 2014,
        "authors": "Taigman, Y., Yang, M., Ranzato, M., & Wolf, L. (Facebook/Meta)",
        "paper": "DeepFace: Closing the Gap to Human-Level Performance in Face Verification",
        "venue": "CVPR 2014",
        "architecture": "Deep CNN con 3D face alignment",
        "embedding_size": 512,
        "training_data": "Social Face Classification (4.4M images, 4K identities)",
        "accuracy": "97.35% on LFW (original), wrapper usa Facenet512",
        "loss": "Softmax + Metric Learning",
        "description": "El modelo de Facebook que acerco el reconocimiento facial al nivel humano. Incluye alineacion 3D de la cara antes de la extraccion de features.",
        "pros": ["Historico", "Wrapper flexible", "Multiples backends"],
        "cons": ["El original es propietario", "Wrapper anade overhead"],
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# WEBCAM MANAGER
# ─────────────────────────────────────────────────────────────────────────────

class WebcamManager:
    def __init__(self):
        self.cap = None
        self.camera_index = 0
        self.is_streaming = False

    def _try_open(self, index: int, backend=None) -> bool:
        try:
            if self.cap is not None:
                self.cap.release()
            self.cap = cv2.VideoCapture(index, backend) if backend else cv2.VideoCapture(index)
            if self.cap.isOpened():
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                ret, _ = self.cap.read()
                if ret:
                    return True
            if self.cap:
                self.cap.release()
                self.cap = None
        except:
            pass
        return False

    def open(self, camera_index: int = 0) -> Tuple[bool, str]:
        backends = [(cv2.CAP_AVFOUNDATION, "AVFoundation")] if sys.platform == 'darwin' else \
                   [(cv2.CAP_DSHOW, "DirectShow")] if sys.platform == 'win32' else \
                   [(cv2.CAP_V4L2, "V4L2")]
        backends.append((None, "Default"))

        for backend, name in backends:
            if self._try_open(camera_index, backend):
                return True, f"Camera opened ({name})"

        for idx in [1, 2]:
            if self._try_open(idx, None):
                self.camera_index = idx
                return True, f"Using camera {idx}"

        return False, "No camera found. Check permissions."

    def read_frame(self) -> Optional[np.ndarray]:
        if self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return None

    def capture_single(self) -> Tuple[Optional[np.ndarray], str]:
        ok, msg = self.open(self.camera_index)
        if not ok:
            return None, msg
        for _ in range(5):
            self.read_frame()
            time.sleep(0.03)
        frame = self.read_frame()
        self.close()
        return (frame, "Captured") if frame is not None else (None, "Capture failed")

    def close(self):
        if self.cap:
            self.cap.release()
            self.cap = None
        self.is_streaming = False


webcam = WebcamManager()


# ─────────────────────────────────────────────────────────────────────────────
# DETECTOR MANAGER
# ─────────────────────────────────────────────────────────────────────────────

class DetectorManager:
    def __init__(self):
        self.current_detector = None
        self.detector_name = None
        self._mtcnn_detector = None

    def load(self, name: str) -> Tuple[bool, str]:
        if self.detector_name == name and self.current_detector:
            return True, ""

        self.detector_name = name
        print(f"[Detector] Cargando {name}...")

        try:
            if name == "opencv_haar":
                self.current_detector = cv2.CascadeClassifier(
                    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
                return (True, "") if not self.current_detector.empty() else (False, "Failed to load Haar")

            elif name == "opencv_yunet":
                model_path = "face_detection_yunet_2023mar.onnx"
                if not os.path.exists(model_path):
                    import urllib.request
                    urllib.request.urlretrieve(
                        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
                        model_path)
                self.current_detector = cv2.FaceDetectorYN.create(model_path, "", (320, 320), 0.5, 0.3, 5000)

            elif name == "mtcnn":
                # Try facenet-pytorch MTCNN first, then original mtcnn
                mtcnn_loaded = False
                try:
                    from facenet_pytorch import MTCNN as FacenetMTCNN
                    self._mtcnn_detector = FacenetMTCNN(keep_all=True, device='cpu')
                    self.current_detector = "mtcnn_facenet"
                    mtcnn_loaded = True
                except ImportError:
                    pass

                if not mtcnn_loaded:
                    try:
                        from mtcnn import MTCNN
                        self._mtcnn_detector = MTCNN()
                        self.current_detector = "mtcnn_original"
                        mtcnn_loaded = True
                    except ImportError:
                        pass

                if not mtcnn_loaded:
                    return False, "MTCNN not available (requires facenet-pytorch or mtcnn package)"

            elif name == "retinaface":
                try:
                    from retinaface import RetinaFace
                    print("[Detector] RetinaFace: pre-cargando modelo...")
                    RetinaFace.build_model()
                    self.current_detector = RetinaFace
                    print("[Detector] RetinaFace: modelo listo")
                except ImportError as e:
                    return False, "RetinaFace not available (pip install retina-face)"
                except Exception as e:
                    return False, f"RetinaFace error: {str(e)[:50]}"

            elif name == "insightface":
                from insightface.app import FaceAnalysis
                app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
                app.prepare(ctx_id=0, det_size=(640, 640))
                self.current_detector = app

            elif name == "mediapipe":
                import mediapipe as mp
                # Use solutions API (stable, no TensorFlow conflicts)
                # model_selection=0 for short range (webcam), 1 for full range
                self.current_detector = mp.solutions.face_detection.FaceDetection(
                    model_selection=0, min_detection_confidence=0.3)

            elif name == "yoloface":
                from ultralytics import YOLO
                if not os.path.exists("yolov10n-face.pt"):
                    return False, "Model yolov10n-face.pt not found"
                self.current_detector = YOLO("yolov10n-face.pt")

            print(f"[Detector] {name} cargado correctamente")
            return True, ""
        except ImportError as e:
            print(f"[Detector] {name} - ImportError: {e}")
            return False, f"Install: {str(e).split()[-1]}"
        except Exception as e:
            print(f"[Detector] {name} - Error: {e}")
            return False, str(e)

    def detect(self, image: np.ndarray) -> List[dict]:
        if image is None or len(image.shape) != 3:
            return []
        h, w = image.shape[:2]
        results = []

        try:
            if self.detector_name == "opencv_haar":
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
                faces = self.current_detector.detectMultiScale(gray, 1.1, 4, minSize=(30, 30))
                results = [{'bbox': (x, y, x+fw, y+fh), 'confidence': 0.99, 'landmarks': {}, 'attributes': {}}
                          for (x, y, fw, fh) in faces]

            elif self.detector_name == "opencv_yunet":
                self.current_detector.setInputSize((w, h))
                _, faces = self.current_detector.detect(image)
                if faces is not None:
                    for f in faces:
                        landmarks = {}
                        if len(f) >= 14:
                            landmarks = {
                                'right_eye': (float(f[4]), float(f[5])),
                                'left_eye': (float(f[6]), float(f[7])),
                                'nose': (float(f[8]), float(f[9])),
                                'mouth_right': (float(f[10]), float(f[11])),
                                'mouth_left': (float(f[12]), float(f[13])),
                            }
                        results.append({
                            'bbox': (max(0,int(f[0])), max(0,int(f[1])),
                                    min(w,int(f[0]+f[2])), min(h,int(f[1]+f[3]))),
                            'confidence': float(f[14]) if len(f) > 14 else 0.99,
                            'landmarks': landmarks,
                            'attributes': {}
                        })

            elif self.detector_name == "mtcnn":
                # Check if MTCNN detector is actually loaded
                if self._mtcnn_detector is None:
                    return results  # Return empty if not available

                if self.current_detector == "mtcnn_facenet":
                    # facenet-pytorch MTCNN
                    from PIL import Image as PILImage
                    pil_img = PILImage.fromarray(image)
                    boxes, probs, points = self._mtcnn_detector.detect(pil_img, landmarks=True)
                    if boxes is not None:
                        for i, (box, prob) in enumerate(zip(boxes, probs)):
                            landmarks = {}
                            if points is not None and i < len(points):
                                pts = points[i]
                                if pts is not None and len(pts) >= 5:
                                    landmarks = {
                                        'left_eye': (float(pts[0][0]), float(pts[0][1])),
                                        'right_eye': (float(pts[1][0]), float(pts[1][1])),
                                        'nose': (float(pts[2][0]), float(pts[2][1])),
                                        'mouth_left': (float(pts[3][0]), float(pts[3][1])),
                                        'mouth_right': (float(pts[4][0]), float(pts[4][1])),
                                    }
                            results.append({
                                'bbox': (max(0,int(box[0])), max(0,int(box[1])),
                                        min(w,int(box[2])), min(h,int(box[3]))),
                                'confidence': float(prob) if prob else 0.99,
                                'landmarks': landmarks,
                                'attributes': {}
                            })
                elif self.current_detector == "mtcnn_original":
                    # Original mtcnn
                    faces = self._mtcnn_detector.detect_faces(image)
                    if faces:  # Check faces is not None and not empty
                        for f in faces:
                            x, y, fw, fh = f['box']
                            keypoints = f.get('keypoints', {})
                            landmarks = {}
                            if keypoints:
                                for k in ['left_eye', 'right_eye', 'nose', 'mouth_left', 'mouth_right']:
                                    if k in keypoints:
                                        landmarks[k] = tuple(keypoints[k])
                            results.append({
                                'bbox': (max(0,x), max(0,y), min(w,x+fw), min(h,y+fh)),
                                'confidence': f['confidence'],
                                'landmarks': landmarks,
                                'attributes': {}
                            })

            elif self.detector_name == "retinaface":
                faces = self.current_detector.detect_faces(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
                if isinstance(faces, dict):
                    for f in faces.values():
                        fa = f['facial_area']
                        landmarks = {}
                        if 'landmarks' in f:
                            for k, v in f['landmarks'].items():
                                landmarks[k] = tuple(v)
                        results.append({
                            'bbox': tuple(fa),
                            'confidence': f.get('score', 0.99),
                            'landmarks': landmarks,
                            'attributes': {}
                        })

            elif self.detector_name == "insightface":
                faces = self.current_detector.get(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
                for f in faces:
                    landmarks = {}
                    if f.kps is not None and len(f.kps) >= 5:
                        landmark_names = ['left_eye', 'right_eye', 'nose', 'mouth_left', 'mouth_right']
                        for name, kp in zip(landmark_names, f.kps):
                            landmarks[name] = (float(kp[0]), float(kp[1]))
                    # Extract age and gender if available
                    attributes = {}
                    if hasattr(f, 'age') and f.age is not None:
                        attributes['age'] = int(f.age)
                    if hasattr(f, 'gender') and f.gender is not None:
                        attributes['gender'] = 'M' if f.gender == 1 else 'F'
                    results.append({
                        'bbox': tuple(f.bbox.astype(int)),
                        'confidence': float(f.det_score),
                        'landmarks': landmarks,
                        'attributes': attributes
                    })

            elif self.detector_name == "mediapipe":
                # Solutions API - process expects RGB image
                # Make a copy to avoid threading issues
                image_copy = image.copy()
                mp_results = self.current_detector.process(image_copy)
                if mp_results and mp_results.detections:
                    for d in mp_results.detections:
                        bb = d.location_data.relative_bounding_box
                        landmarks = {}
                        if d.location_data.relative_keypoints:
                            kp_names = ['right_eye', 'left_eye', 'nose', 'mouth', 'right_ear', 'left_ear']
                            for i, kp in enumerate(d.location_data.relative_keypoints):
                                if i < len(kp_names):
                                    landmarks[kp_names[i]] = (int(kp.x * w), int(kp.y * h))
                        results.append({
                            'bbox': (max(0, int(bb.xmin * w)), max(0, int(bb.ymin * h)),
                                    min(w, int((bb.xmin + bb.width) * w)), min(h, int((bb.ymin + bb.height) * h))),
                            'confidence': d.score[0] if d.score else 0.0,
                            'landmarks': landmarks,
                            'attributes': {}
                        })

            elif self.detector_name == "yoloface":
                res = self.current_detector.predict(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), conf=0.25, verbose=False)
                results = [{'bbox': tuple(map(int, box.xyxy[0].tolist())),
                           'confidence': float(box.conf[0]), 'landmarks': {}, 'attributes': {}}
                          for box in res[0].boxes]

        except Exception as e:
            print(f"[Detector] {self.detector_name} detection error: {e}")
        return results


# ─────────────────────────────────────────────────────────────────────────────
# RECOGNIZER MANAGER
# ─────────────────────────────────────────────────────────────────────────────

class RecognizerManager:
    def __init__(self):
        self.recognizer = None
        self.name = None
        self.database = {}
        self.thresholds = {"facenet": 0.7, "arcface": 0.4, "sface": 0.363, "deepface": 0.4}
        self._sface = self._yunet = None
        self.mtcnn = None

    def load(self, name: str) -> Tuple[bool, str]:
        if self.name == name and self.recognizer:
            return True, ""
        self.name = name
        self.database = {}

        try:
            if name == "facenet":
                from facenet_pytorch import MTCNN, InceptionResnetV1
                self.mtcnn = MTCNN(image_size=160, margin=20, keep_all=True, device='cpu')
                self.recognizer = InceptionResnetV1(pretrained='vggface2').eval()

            elif name == "arcface":
                from insightface.app import FaceAnalysis
                app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
                app.prepare(ctx_id=0, det_size=(640, 640))
                self.recognizer = app

            elif name == "sface":
                for path, url in [
                    ("face_recognition_sface_2021dec.onnx",
                     "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"),
                    ("face_detection_yunet_2023mar.onnx",
                     "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx")
                ]:
                    if not os.path.exists(path):
                        import urllib.request
                        urllib.request.urlretrieve(url, path)
                self._sface = cv2.FaceRecognizerSF.create("face_recognition_sface_2021dec.onnx", "")
                self._yunet = cv2.FaceDetectorYN.create("face_detection_yunet_2023mar.onnx", "", (320,320), 0.5, 0.3, 5000)
                self.recognizer = "sface"

            elif name == "deepface":
                self.recognizer = "deepface"

            return True, ""
        except ImportError as e:
            return False, f"Install: {str(e).split()[-1]}"
        except Exception as e:
            return False, str(e)

    def get_embeddings(self, image: np.ndarray) -> List[Tuple[np.ndarray, Tuple]]:
        if image is None:
            return []
        h, w = image.shape[:2]
        embeddings = []

        try:
            if self.name == "facenet":
                from PIL import Image as PILImage
                img = PILImage.fromarray(image)
                faces, _ = self.mtcnn.detect(img)
                if faces is not None:
                    cropped = self.mtcnn(img)
                    if cropped is not None:
                        for face_tensor, bbox in zip(cropped, faces):
                            emb = self.recognizer(face_tensor.unsqueeze(0)).detach().numpy()[0]
                            embeddings.append((emb, tuple(map(int, bbox))))

            elif self.name == "arcface":
                faces = self.recognizer.get(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
                embeddings = [(f.embedding, tuple(f.bbox.astype(int))) for f in faces]

            elif self.name == "sface":
                self._yunet.setInputSize((w, h))
                _, faces = self._yunet.detect(image)
                if faces is not None:
                    for f in faces:
                        aligned = self._sface.alignCrop(image, f)
                        emb = self._sface.feature(aligned).flatten()
                        embeddings.append((emb, (int(f[0]), int(f[1]), int(f[0]+f[2]), int(f[1]+f[3]))))

            elif self.name == "deepface":
                from deepface import DeepFace
                import tempfile
                with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
                    cv2.imwrite(tmp.name, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
                    try:
                        results = DeepFace.represent(tmp.name, model_name="Facenet512",
                                                    detector_backend="opencv", enforce_detection=False)
                        for r in results:
                            fa = r.get('facial_area', {})
                            embeddings.append((np.array(r['embedding']),
                                (fa.get('x',0), fa.get('y',0), fa.get('x',0)+fa.get('w',100), fa.get('y',0)+fa.get('h',100))))
                    finally:
                        os.unlink(tmp.name)
        except Exception as e:
            print(f"Embedding error ({self.name}): {e}")
        return embeddings

    def similarity(self, e1: np.ndarray, e2: np.ndarray) -> float:
        if self.name == "sface":
            return float(self._sface.match(e1.reshape(1,-1), e2.reshape(1,-1), cv2.FaceRecognizerSF_FR_COSINE))
        return float(np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2) + 1e-8))

    def register(self, name: str, image: np.ndarray) -> Tuple[bool, str]:
        embs = self.get_embeddings(image)
        if not embs:
            return False, "No face detected"
        emb, bbox = embs[0]
        x1, y1, x2, y2 = [max(0, int(v)) for v in bbox]
        x2, y2 = min(image.shape[1], x2), min(image.shape[0], y2)
        thumb = cv2.resize(image[y1:y2, x1:x2], (100, 100)) if x2 > x1 and y2 > y1 else np.zeros((100,100,3), dtype=np.uint8)
        self.database[name] = {'embedding': emb, 'image': thumb}
        return True, f"Registered ({len(emb)}D)"

    def recognize(self, image: np.ndarray, threshold: float = None) -> List[dict]:
        """Recognize faces - returns ALL faces with similarity to ALL database entries"""
        embs = self.get_embeddings(image)
        if not embs:
            return []

        th = threshold or self.thresholds.get(self.name, 0.5)
        results = []

        for emb, bbox in embs:
            # Calculate similarity to ALL registered faces
            all_similarities = {}
            best_name, best_sim = None, -1

            for name, data in self.database.items():
                sim = self.similarity(emb, data['embedding'])
                all_similarities[name] = sim
                if sim > best_sim:
                    best_sim, best_name = sim, name

            results.append({
                'bbox': bbox,
                'name': best_name if best_sim > th else "Unknown",
                'similarity': best_sim,
                'is_match': best_sim > th,
                'all_similarities': all_similarities  # All comparisons
            })
        return results

    def gallery(self):
        return [(d['image'], n) for n, d in self.database.items()]


detector = DetectorManager()
recognizer = RecognizerManager()

# Pre-load detector - try YuNet first (lightweight, no TensorFlow conflicts)
for d in ["opencv_yunet", "insightface", "opencv_haar"]:
    if detector.load(d)[0]:
        print(f"Default detector loaded: {d}")
        break


# ─────────────────────────────────────────────────────────────────────────────
# ANONYMIZATION FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def anonymize_face(image: np.ndarray, bbox: Tuple[int, int, int, int], method: str, custom_image: Optional[np.ndarray] = None) -> np.ndarray:
    """Apply anonymization to a face region."""
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(image.shape[1], x2), min(image.shape[0], y2)

    if x2 <= x1 or y2 <= y1:
        return image

    face_region = image[y1:y2, x1:x2].copy()
    h, w = face_region.shape[:2]

    if method == "blur":
        kernel_size = max(51, (min(w, h) // 3) | 1)
        blurred = cv2.GaussianBlur(face_region, (kernel_size, kernel_size), 30)
        image[y1:y2, x1:x2] = blurred

    elif method == "pixelate":
        pixel_size = max(8, min(w, h) // 10)
        small = cv2.resize(face_region, (max(1, w // pixel_size), max(1, h // pixel_size)), interpolation=cv2.INTER_LINEAR)
        pixelated = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
        image[y1:y2, x1:x2] = pixelated

    elif method == "black":
        image[y1:y2, x1:x2] = 0

    elif method == "white":
        image[y1:y2, x1:x2] = 255

    elif method == "emoji":
        center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
        radius = min(x2 - x1, y2 - y1) // 2
        cv2.circle(image, (center_x, center_y), radius, (255, 255, 0), -1)
        cv2.circle(image, (center_x, center_y), radius, (0, 0, 0), 2)
        eye_radius = max(3, radius // 8)
        eye_y = center_y - radius // 4
        cv2.circle(image, (center_x - radius // 3, eye_y), eye_radius, (0, 0, 0), -1)
        cv2.circle(image, (center_x + radius // 3, eye_y), eye_radius, (0, 0, 0), -1)
        smile_y = center_y + radius // 4
        cv2.ellipse(image, (center_x, smile_y), (radius // 2, radius // 4), 0, 0, 180, (0, 0, 0), 2)

    elif method == "custom" and custom_image is not None:
        custom_resized = cv2.resize(custom_image, (w, h))
        if len(custom_resized.shape) == 3 and custom_resized.shape[2] == 4:
            alpha = custom_resized[:, :, 3:4] / 255.0
            custom_rgb = custom_resized[:, :, :3]
            image[y1:y2, x1:x2] = (custom_rgb * alpha + face_region * (1 - alpha)).astype(np.uint8)
        else:
            image[y1:y2, x1:x2] = custom_resized[:, :, :3] if len(custom_resized.shape) == 3 else custom_resized

    return image


def apply_anonymization(image: np.ndarray, method: str, custom_image: Optional[np.ndarray] = None) -> Tuple[np.ndarray, str]:
    """Detect faces and apply anonymization."""
    if image is None:
        return None, "No image"

    dets = detector.detect(image)

    if not dets:
        return image, "No faces detected"

    result = image.copy()
    for det in dets:
        result = anonymize_face(result, det['bbox'], method, custom_image)

    return result, f"Anonymized {len(dets)} face(s)"


# ─────────────────────────────────────────────────────────────────────────────
# DRAWING FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def draw_detections(image: np.ndarray, detections: List[dict], show_landmarks: bool = True) -> np.ndarray:
    if image is None:
        return None
    img = image.copy()
    for idx, det in enumerate(detections):
        x1, y1, x2, y2 = map(int, det['bbox'])
        cv2.rectangle(img, (x1+1, y1+1), (x2+1, y2+1), (0,0,0), 1)
        cv2.rectangle(img, (x1, y1), (x2, y2), (255,255,255), 1)

        # Build label with confidence and attributes
        label_parts = [f"{det['confidence']:.0%}"]
        if det.get('attributes'):
            attrs = det['attributes']
            if 'age' in attrs:
                label_parts.append(f"~{attrs['age']}y")
            if 'gender' in attrs:
                label_parts.append(attrs['gender'])
        label = " ".join(label_parts)
        cv2.putText(img, label, (x1, y1-4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255,255,255), 1)

        # Landmarks
        if show_landmarks and det.get('landmarks'):
            for lm_name, (lx, ly) in det['landmarks'].items():
                cv2.circle(img, (int(lx), int(ly)), 2, (255,255,255), -1)
    return img


def draw_recognition(image: np.ndarray, results: List[dict], threshold: float) -> np.ndarray:
    """Draw recognition results showing similarity to ALL registered faces"""
    if image is None or not results:
        return image
    img = image.copy()
    for r in results:
        x1, y1, x2, y2 = map(int, r['bbox'])
        color = (100,255,100) if r['is_match'] else (255,100,100)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

        # Main label
        label = f"{r['name']} {r['similarity']:.0%}"
        cv2.putText(img, label, (x1, y1-8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return img


# ─────────────────────────────────────────────────────────────────────────────
# UI MAPPINGS
# ─────────────────────────────────────────────────────────────────────────────

DET_MODELS = ["MTCNN", "RetinaFace", "InsightFace", "YuNet", "MediaPipe", "Haar", "YOLOv10-Face"]
REC_MODELS = ["FaceNet", "ArcFace", "SFace", "DeepFace"]

DET_MAP = {"MTCNN": "mtcnn", "RetinaFace": "retinaface", "InsightFace": "insightface",
           "YuNet": "opencv_yunet", "MediaPipe": "mediapipe", "Haar": "opencv_haar", "YOLOv10-Face": "yoloface"}
REC_MAP = {"FaceNet": "facenet", "ArcFace": "arcface", "SFace": "sface", "DeepFace": "deepface"}


# ─────────────────────────────────────────────────────────────────────────────
# UI FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def capture():
    frame, msg = webcam.capture_single()
    return frame, msg

def do_detect(image, model, landmarks):
    if image is None:
        return None, "No image"
    ok, err = detector.load(DET_MAP.get(model, "opencv_yunet"))
    if not ok:
        return None, err
    t = time.time()
    dets = detector.detect(image)
    ms = (time.time() - t) * 1000
    return draw_detections(image, dets, landmarks), f"{len(dets)} face(s) - {ms:.0f}ms"

def do_load_rec(model):
    ok, err = recognizer.load(REC_MAP.get(model))
    th = recognizer.thresholds.get(REC_MAP.get(model), 0.5)
    return (f"Loaded {model}" if ok else err), [], gr.update(choices=[]), th

def do_register(name, image):
    if not name or not name.strip():
        return "Enter a name", recognizer.gallery(), gr.update(choices=list(recognizer.database.keys()))
    if image is None:
        return "No image", recognizer.gallery(), gr.update(choices=list(recognizer.database.keys()))
    if not recognizer.recognizer:
        return "Load a model first", recognizer.gallery(), gr.update(choices=list(recognizer.database.keys()))
    name = name.strip()
    if name in recognizer.database:
        return f"'{name}' exists", recognizer.gallery(), gr.update(choices=list(recognizer.database.keys()))
    ok, msg = recognizer.register(name, image)
    return msg, recognizer.gallery(), gr.update(choices=list(recognizer.database.keys()))

def do_delete(name):
    if name and name in recognizer.database:
        del recognizer.database[name]
        return f"Deleted {name}", recognizer.gallery(), gr.update(choices=list(recognizer.database.keys()))
    return "Select a person", recognizer.gallery(), gr.update(choices=list(recognizer.database.keys()))

def do_clear():
    recognizer.database = {}
    return "Cleared", [], gr.update(choices=[])

def do_recognize(image, threshold):
    """Recognition with detailed similarity report for ALL faces"""
    if image is None:
        return "No image", None
    if not recognizer.database:
        return "Register faces first", None

    print(f"[Recognize] Analizando imagen con umbral {threshold:.0%}...")
    results = recognizer.recognize(image, threshold)
    if not results:
        return "No faces detected", None

    # Build detailed report with clearer format
    lines = []
    lines.append(f"Se detectaron {len(results)} cara(s) en la imagen")
    lines.append(f"Umbral de coincidencia: {threshold:.0%}")
    lines.append(f"Personas registradas: {', '.join(recognizer.database.keys())}")
    lines.append("")

    for i, r in enumerate(results):
        lines.append("─" * 40)
        lines.append(f"CARA {i+1} de {len(results)}")
        lines.append("─" * 40)

        if r['is_match']:
            lines.append(f"✅ COINCIDE con: {r['name']} ({r['similarity']:.1%})")
        else:
            lines.append(f"❌ NO COINCIDE (mejor candidato: {r['name']} con {r['similarity']:.1%})")

        # Show similarity to ALL registered faces
        if r.get('all_similarities'):
            lines.append("")
            lines.append("Similitud con cada persona registrada:")
            for name, sim in sorted(r['all_similarities'].items(), key=lambda x: -x[1]):
                if sim >= threshold:
                    lines.append(f"  ✓ {name}: {sim:.1%} (supera umbral)")
                else:
                    lines.append(f"    {name}: {sim:.1%}")
        lines.append("")

    print(f"[Recognize] Análisis completado: {len(results)} caras")
    return "\n".join(lines), draw_recognition(image, results, threshold)

def get_detector_info(model):
    info = DETECTOR_INFO.get(DET_MAP.get(model, ""), {})
    if not info:
        return "No information available"
    return f"""### {info['full_name']}

**Year:** {info['year']}
**Authors:** {info['authors']}
**Paper:** {info['paper']}
**Venue:** {info['venue']}

**Architecture:** {info['architecture']}
**Training Data:** {info['training_data']}
**Accuracy:** {info['accuracy']}
**Landmarks:** {info['landmarks']}

{info['description']}

**Pros:** {', '.join(info['pros'])}
**Cons:** {', '.join(info['cons'])}"""

def get_recognizer_info(model):
    info = RECOGNIZER_INFO.get(REC_MAP.get(model, ""), {})
    if not info:
        return "No information available"
    return f"""### {info['full_name']}

**Year:** {info['year']}
**Authors:** {info['authors']}
**Paper:** {info['paper']}
**Venue:** {info['venue']}

**Architecture:** {info['architecture']}
**Embedding Size:** {info['embedding_size']}D
**Training Data:** {info['training_data']}
**Accuracy:** {info['accuracy']}
**Loss Function:** {info['loss']}

{info['description']}

**Pros:** {', '.join(info['pros'])}
**Cons:** {', '.join(info['cons'])}"""

def compare_all(image):
    """Compare detection models on the same image (excluding RetinaFace - too slow)."""
    if image is None:
        return [None] * 6 + ["No image"]

    print("\n" + "="*50)
    print("[Compare] Starting comparison of 6 models...")
    print("="*50)

    # RetinaFace excluded (too slow ~10s/image). Still available in Detect tab.
    all_models = [
        ("MTCNN", "mtcnn"),
        ("InsightFace", "insightface"),
        ("YuNet", "opencv_yunet"),
        ("MediaPipe", "mediapipe"),
        ("Haar", "opencv_haar"),
        ("YOLOv10-Face", "yoloface"),
    ]

    outputs = []
    results_text = []
    # Use a temporary detector so we don't corrupt the global one
    temp = DetectorManager()

    for i, (name, key) in enumerate(all_models):
        print(f"[Compare] ({i+1}/{len(all_models)}) {name}...")
        try:
            ok, err = temp.load(key)
            if ok:
                t = time.time()
                dets = temp.detect(image)
                ms = (time.time() - t) * 1000
                outputs.append(draw_detections(image, dets, True))
                results_text.append(f"{name}: {len(dets)} faces, {ms:.0f}ms")
                print(f"[Compare]   {name}: {len(dets)} faces in {ms:.0f}ms")
            else:
                outputs.append(None)
                results_text.append(f"{name}: not available")
                print(f"[Compare]   {name}: not available - {err}")
        except Exception as e:
            outputs.append(None)
            results_text.append(f"{name}: error")
            print(f"[Compare]   {name}: ERROR - {e}")
        # Release model memory before loading next
        temp.current_detector = None
        temp._mtcnn_detector = None

    print("="*50)
    print("[Compare] Done!")
    print("="*50 + "\n")

    return outputs + ["\n".join(results_text)]

def do_anonymize(image, method, custom_img):
    """Apply anonymization to an image."""
    if image is None:
        return None, "No image"

    custom_array = None
    if method == "custom" and custom_img is not None:
        custom_array = np.array(custom_img)

    result, msg = apply_anonymization(image, method, custom_array)
    return result, msg

def create_error_image(message, width=640, height=480):
    """Create an image with an error message."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:] = (40, 40, 40)  # Dark gray background

    # Draw error message
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    thickness = 2

    # Split message into lines
    lines = message.split('\n')
    y_offset = height // 2 - (len(lines) * 30) // 2

    for line in lines:
        text_size = cv2.getTextSize(line, font, font_scale, thickness)[0]
        x = (width - text_size[0]) // 2
        cv2.putText(img, line, (x, y_offset), font, font_scale, (100, 100, 255), thickness)
        y_offset += 35

    return img

def start_live(model, landmarks):
    ok, err = detector.load(DET_MAP.get(model, "opencv_yunet"))
    if not ok:
        # Show error image with message
        error_msg = f"Model '{model}' not available\n{err}\nTry: InsightFace, YuNet, Haar, MediaPipe"
        yield create_error_image(error_msg)
        return
    success, _ = webcam.open(0)
    if not success:
        yield create_error_image("Could not open webcam\nCheck if camera is connected")
        return
    webcam.is_streaming = True
    try:
        while webcam.is_streaming:
            frame = webcam.read_frame()
            if frame is not None:
                dets = detector.detect(frame)
                yield draw_detections(frame, dets, landmarks)
            time.sleep(0.05)
    finally:
        webcam.close()

def stop_live():
    webcam.is_streaming = False
    webcam.close()
    return None

def start_live_anon(method, custom_img):
    """Live anonymization stream."""
    success, _ = webcam.open(0)
    if not success:
        yield create_error_image("Could not open webcam\nCheck if camera is connected")
        return

    custom_array = None
    if method == "custom" and custom_img is not None:   
        custom_array = np.array(custom_img)

    webcam.is_streaming = True
    try:
        while webcam.is_streaming:
            frame = webcam.read_frame()
            if frame is not None:
                dets = detector.detect(frame)
                result = frame.copy()
                for det in dets:
                    result = anonymize_face(result, det['bbox'], method, custom_array)
                yield result
            time.sleep(0.05)
    finally:
        webcam.close()


# ─────────────────────────────────────────────────────────────────────────────
# GRADIO INTERFACE
# ─────────────────────────────────────────────────────────────────────────────

css = """
:root {
    --primary: #1a1a1a;
    --secondary: #2a2a2a;
    --accent: #ffffff;
    --text: #e0e0e0;
    --text-dim: #888888;
}
.gradio-container {
    max-width: 1400px !important;
    margin: 0 auto !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}
.gr-button-primary {
    background: #333 !important;
    border: 1px solid #444 !important;
}
.gr-button-primary:hover {
    background: #444 !important;
}
footer { display: none !important; }
.gr-box { border-radius: 8px !important; }
h1, h2, h3 { font-weight: 300 !important; letter-spacing: -0.02em !important; }
.center-content {
    display: flex !important;
    justify-content: center !important;
    align-items: center !important;
}
.main-container {
    max-width: 1200px !important;
    margin: 0 auto !important;
    padding: 0 20px !important;
}

/* Table styling - LIGHT BACKGROUND with dark text */
.gradio-container table,
.gr-box table,
div table {
    width: 100% !important;
    border-collapse: collapse !important;
    margin: 20px 0 !important;
    background: #ffffff !important;
}
.gradio-container th,
.gradio-container td,
.gr-box th,
.gr-box td,
div th,
div td {
    padding: 12px 8px !important;
    text-align: left !important;
    border-bottom: 1px solid #ddd !important;
    color: #111111 !important;
    background: transparent !important;
}
.gradio-container thead tr,
.gr-box thead tr,
div thead tr {
    background: #f5f5f5 !important;
}
.gradio-container th,
.gr-box th,
div th {
    background: #e8e8e8 !important;
    font-weight: 600 !important;
    color: #000000 !important;
    border-bottom: 2px solid #ccc !important;
}
.gradio-container tbody tr,
.gr-box tbody tr,
div tbody tr {
    background: #ffffff !important;
}
.gradio-container tbody tr:nth-child(even),
.gr-box tbody tr:nth-child(even),
div tbody tr:nth-child(even) {
    background: #f9f9f9 !important;
}
.gradio-container tr:hover td,
.gr-box tr:hover td,
div tr:hover td {
    background: #e3f2fd !important;
    color: #000000 !important;
}
.gradio-container tbody td,
.gr-box tbody td,
div tbody td {
    color: #222222 !important;
}
"""

with gr.Blocks(css=css, title=f"Artefacto v{VERSION}", theme=gr.themes.Base(
    primary_hue="neutral",
    secondary_hue="neutral",
    neutral_hue="neutral",
    font=("Inter", "system-ui", "sans-serif")
)) as app:

    gr.HTML(f"""
        <div style="padding: 40px 0 30px; text-align: center;">
            <h1 style="font-size: 2.5em; font-weight: 200; margin: 0; letter-spacing: -0.03em;">
                artefacto</h1>
            <p style="color: #666; font-size: 0.9em; margin: 8px 0 0; font-weight: 300;">
                Yet The Faces - v{VERSION}</p>
        </div>
    """)

    with gr.Tabs():

        # ─────────────────────────────────────────────────────────────────
        # LIVE TAB
        # ─────────────────────────────────────────────────────────────────
        with gr.Tab("Live"):
            with gr.Row():
                with gr.Column(scale=1):
                    live_model = gr.Dropdown(DET_MODELS, value="InsightFace", label="Model")
                    live_landmarks = gr.Checkbox(value=True, label="Show Landmarks")
                    with gr.Row():
                        start_btn = gr.Button("Start", variant="primary")
                        stop_btn = gr.Button("Stop")
                with gr.Column(scale=3):
                    live_output = gr.Image(label="Live Detection", height=480)

            start_btn.click(start_live, [live_model, live_landmarks], [live_output])
            stop_btn.click(stop_live, outputs=[live_output])

        # ─────────────────────────────────────────────────────────────────
        # DETECT TAB
        # ─────────────────────────────────────────────────────────────────
        with gr.Tab("Detect"):
            with gr.Row():
                with gr.Column(scale=1):
                    det_model = gr.Dropdown(DET_MODELS, value="InsightFace", label="Model")
                    det_landmarks = gr.Checkbox(value=True, label="Show Landmarks")
                    det_input = gr.Image(label="Input Image", type="numpy", height=250)
                    with gr.Row():
                        det_capture = gr.Button("Capture from Webcam")
                        det_btn = gr.Button("Detect Faces", variant="primary")
                    det_status = gr.Markdown()
                with gr.Column(scale=1):
                    det_output = gr.Image(label="Detection Result", height=350, interactive=False)
                    det_info = gr.Markdown()

            det_capture.click(capture, outputs=[det_input, det_status])
            det_btn.click(do_detect, [det_input, det_model, det_landmarks], [det_output, det_status])
            det_model.change(get_detector_info, [det_model], [det_info])
            app.load(get_detector_info, [det_model], [det_info])

        # ─────────────────────────────────────────────────────────────────
        # RECOGNIZE TAB
        # ─────────────────────────────────────────────────────────────────
        with gr.Tab("Recognize"):
            with gr.Row():
                with gr.Column(scale=1):
                    rec_model = gr.Dropdown(REC_MODELS, value="ArcFace", label="Model")
                    load_btn = gr.Button("Load Model")
                    load_status = gr.Markdown()
                    gr.Markdown("---")
                    gr.Markdown("**Register Face**")
                    reg_name = gr.Textbox(label="Name", placeholder="Enter name...")
                    reg_img = gr.Image(label="Photo", type="numpy", height=150)
                    with gr.Row():
                        reg_capture = gr.Button("Capture")
                        reg_btn = gr.Button("Register", variant="primary")
                    reg_status = gr.Markdown()

                with gr.Column(scale=1):
                    gr.Markdown("**Database**")
                    gallery = gr.Gallery(label="Registered Faces", columns=4, height=150, object_fit="cover")
                    with gr.Row():
                        del_dd = gr.Dropdown(label="Select to Delete", choices=[])
                        del_btn = gr.Button("Delete")
                    clr_btn = gr.Button("Clear All", size="sm")

                with gr.Column(scale=1):
                    gr.Markdown("**Recognition Test**")
                    rec_th = gr.Slider(0.1, 0.9, 0.4, 0.05, label="Threshold")
                    rec_in = gr.Image(label="Test Image", type="numpy", height=150)
                    with gr.Row():
                        rec_capture = gr.Button("Capture")
                        rec_btn = gr.Button("Recognize", variant="primary")
                    rec_out = gr.Image(label="Result", height=200, interactive=False)
                    rec_txt = gr.Markdown()

            rec_info = gr.Markdown()

            reg_capture.click(capture, outputs=[reg_img, reg_status])
            rec_capture.click(capture, outputs=[rec_in, rec_txt])
            load_btn.click(do_load_rec, [rec_model], [load_status, gallery, del_dd, rec_th])
            reg_btn.click(do_register, [reg_name, reg_img], [reg_status, gallery, del_dd])
            del_btn.click(do_delete, [del_dd], [reg_status, gallery, del_dd])
            clr_btn.click(do_clear, outputs=[reg_status, gallery, del_dd])
            rec_btn.click(do_recognize, [rec_in, rec_th], [rec_txt, rec_out])
            rec_model.change(get_recognizer_info, [rec_model], [rec_info])
            app.load(get_recognizer_info, [rec_model], [rec_info])

        # ─────────────────────────────────────────────────────────────────
        # ANONYMIZE TAB
        # ─────────────────────────────────────────────────────────────────
        with gr.Tab("Anonymize"):
            gr.Markdown("### Face Anonymization")
            gr.Markdown("Detect and anonymize faces using various methods. Select Image or Live mode below.")

            with gr.Tabs():
                with gr.Tab("Image Mode"):
                    with gr.Row():
                        with gr.Column(scale=1):
                            anon_method = gr.Radio(
                                choices=["blur", "pixelate", "black", "white", "emoji", "custom"],
                                value="blur",
                                label="Anonymization Method"
                            )
                            anon_custom_img = gr.Image(label="Custom Mask (only for 'custom' method)", type="pil", height=100)
                            gr.Markdown("---")
                            anon_input = gr.Image(label="Upload or Drop Image", type="numpy", height=200, sources=["upload", "clipboard"])
                            anon_btn = gr.Button("Anonymize Image", variant="primary")
                            anon_status = gr.Markdown()
                        with gr.Column(scale=1):
                            anon_output = gr.Image(label="Anonymized Result", height=400, interactive=False)

                    anon_btn.click(do_anonymize, [anon_input, anon_method, anon_custom_img], [anon_output, anon_status])

                with gr.Tab("Live Mode"):
                    with gr.Row():
                        with gr.Column(scale=1):
                            live_anon_method = gr.Radio(
                                choices=["blur", "pixelate", "black", "white", "emoji", "custom"],
                                value="blur",
                                label="Anonymization Method"
                            )
                            live_anon_custom = gr.Image(label="Custom Mask (only for 'custom' method)", type="pil", height=100)
                            gr.Markdown("---")
                            with gr.Row():
                                live_anon_start = gr.Button("Start Webcam", variant="primary")
                                live_anon_stop = gr.Button("Stop")
                        with gr.Column(scale=2):
                            live_anon_output = gr.Image(label="Live Anonymized Feed", height=400)

                    live_anon_start.click(start_live_anon, [live_anon_method, live_anon_custom], [live_anon_output])
                    live_anon_stop.click(stop_live, outputs=[live_anon_output])

        # ─────────────────────────────────────────────────────────────────
        # COMPARE TAB
        # ─────────────────────────────────────────────────────────────────
        with gr.Tab("Compare"):
            gr.Markdown("### Compare All Detection Models")
            gr.Markdown("Upload an image to compare detection results across all available models.")

            cmp_input = gr.Image(label="Input Image", type="numpy", height=200, sources=["upload", "clipboard"])
            with gr.Row():
                cmp_capture = gr.Button("Capture from Webcam")
                cmp_btn = gr.Button("Compare All Models", variant="primary")

            with gr.Row():
                cmp_1 = gr.Image(label="MTCNN", height=200, interactive=False)
                cmp_2 = gr.Image(label="InsightFace", height=200, interactive=False)
                cmp_3 = gr.Image(label="YuNet", height=200, interactive=False)
            with gr.Row():
                cmp_4 = gr.Image(label="MediaPipe", height=200, interactive=False)
                cmp_5 = gr.Image(label="Haar", height=200, interactive=False)
                cmp_6 = gr.Image(label="YOLOv10-Face", height=200, interactive=False)

            gr.Markdown("*RetinaFace excluido de Compare (muy lento). Disponible en Detect.*")
            cmp_results = gr.Markdown()

            cmp_capture.click(capture, outputs=[cmp_input, cmp_results])
            cmp_btn.click(compare_all, [cmp_input], [cmp_1, cmp_2, cmp_3, cmp_4, cmp_5, cmp_6, cmp_results])

        # ─────────────────────────────────────────────────────────────────
        # MODELS TAB - COMPLETE INFORMATION FROM YETTHEFACES.TXT
        # ─────────────────────────────────────────────────────────────────
        with gr.Tab("Models"):
            gr.HTML("""
<div style="max-width: 1200px; margin: 0 auto; padding: 20px; color: #222222; line-height: 1.6;">

<!-- ═══════════════════════════════════════════════════════════════════════════ -->
<!-- INTRODUCTION -->
<!-- ═══════════════════════════════════════════════════════════════════════════ -->

<h1 style="font-weight: 300; margin-bottom: 10px; color: #111; font-size: 1.8em;">Facial Recognition Technology: Technical Guide</h1>

<p style="color: #444; margin-bottom: 30px; font-size: 0.95em;">
Facial recognition is one of the most powerful and controversial biometric technologies of the last decade.
This guide provides an exhaustive analysis from two opposing perspectives: its assistive potential for people
with prosopagnosia (2-2.5% of world population, approximately 300 million people) and its problematic use in
mass surveillance, where NIST studies show false positive rates 10 to 100 times higher for African and Asian
faces compared to Caucasian ones. The technology is the same; what differs radically are the design decisions,
consent, and governance.
</p>

<!-- ═══════════════════════════════════════════════════════════════════════════ -->
<!-- DETECTION VS RECOGNITION -->
<!-- ═══════════════════════════════════════════════════════════════════════════ -->

<h2 style="font-weight: 300; margin: 40px 0 20px; color: #111; border-bottom: 1px solid #444; padding-bottom: 10px;">Technical Fundamentals: Detection vs Recognition</h2>

<p style="color: #333; margin-bottom: 20px;">
Before exploring specific models, it's crucial to distinguish two technically different processes that are often confused.
</p>

<div style="display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-bottom: 30px;">
<div style="background: #f5f5f5; padding: 20px; border-radius: 8px; border-left: 3px solid #4a9eff;">
<h3 style="color: #4a9eff; margin-top: 0;">Face Detection</h3>
<p style="color: #444; margin-bottom: 10px;"><strong>Question:</strong> "Where are faces in this image?"</p>
<p style="color: #555; font-size: 0.9em;">
Output: Bounding box coordinates and facial landmarks (eyes, nose, mouth). Classic algorithms include Viola-Jones
Haar cascades, while modern ones use convolutional networks like MTCNN (3-stage architecture: P-Net, R-Net, O-Net)
or RetinaFace (dense single-stage detector with excellent crowd performance).
</p>
</div>
<div style="background: #f5f5f5; padding: 20px; border-radius: 8px; border-left: 3px solid #ff6b6b;">
<h3 style="color: #ff6b6b; margin-top: 0;">Face Recognition</h3>
<p style="color: #444; margin-bottom: 10px;"><strong>Question:</strong> "Who is this person?"</p>
<p style="color: #555; font-size: 0.9em;">
Compares facial embeddings - high-dimensional vector representations (typically 128 or 512 dimensions) that encode
unique facial features. Models like ArcFace (99.40% LFW) and FaceNet (99.65% LFW) generate these embeddings,
which are then compared using cosine or Euclidean distance against a database.
</p>
</div>
</div>

<!-- ═══════════════════════════════════════════════════════════════════════════ -->
<!-- DETECTION MODELS TABLE -->
<!-- ═══════════════════════════════════════════════════════════════════════════ -->

<h2 style="font-weight: 300; margin: 40px 0 20px; color: #111; border-bottom: 1px solid #444; padding-bottom: 10px;">Face Detection Models</h2>

<div style="overflow-x: auto;">
<table style="width: 100%; border-collapse: collapse; margin-bottom: 30px; font-size: 0.85em; background: #f5f5f5;">
<thead>
<tr style="background: #e0e0e0;">
<th style="padding: 12px 8px; text-align: left; color: #111; border-bottom: 2px solid #ccc;">Model</th>
<th style="padding: 12px 8px; text-align: left; color: #111; border-bottom: 2px solid #ccc;">Year</th>
<th style="padding: 12px 8px; text-align: left; color: #111; border-bottom: 2px solid #ccc;">Authors/Origin</th>
<th style="padding: 12px 8px; text-align: left; color: #111; border-bottom: 2px solid #ccc;">Architecture</th>
<th style="padding: 12px 8px; text-align: left; color: #111; border-bottom: 2px solid #ccc;">WIDER FACE (E/M/H)</th>
<th style="padding: 12px 8px; text-align: left; color: #111; border-bottom: 2px solid #ccc;">Speed</th>
<th style="padding: 12px 8px; text-align: left; color: #111; border-bottom: 2px solid #ccc;">Size</th>
<th style="padding: 12px 8px; text-align: left; color: #111; border-bottom: 2px solid #ccc;">Best For</th>
</tr>
</thead>
<tbody>
<tr style="background: #ffffff;"><td style="padding: 10px 8px; color: #222222;"><strong>MTCNN</strong></td><td style="padding: 10px 8px; color: #222222;">2016</td><td style="padding: 10px 8px; color: #222222;">Zhang et al. (CAS China)</td><td style="padding: 10px 8px; color: #222222;">Cascade: P-Net, R-Net, O-Net</td><td style="padding: 10px 8px; color: #222222;">85.1/82.0/60.7</td><td style="padding: 10px 8px; color: #222222;">30-60 FPS</td><td style="padding: 10px 8px; color: #222222;">~2 MB</td><td style="padding: 10px 8px; color: #222222;">General use, limited resources</td></tr>
<tr style="background: #f0f0f0;"><td style="padding: 10px 8px; color: #222222;"><strong>RetinaFace-R50</strong></td><td style="padding: 10px 8px; color: #222222;">2019</td><td style="padding: 10px 8px; color: #222222;">Deng et al. (Imperial/InsightFace)</td><td style="padding: 10px 8px; color: #222222;">Single-shot + FPN + Context</td><td style="padding: 10px 8px; color: #222222;">96.5/95.6/90.4</td><td style="padding: 10px 8px; color: #222222;">15-25 FPS</td><td style="padding: 10px 8px; color: #222222;">~100 MB</td><td style="padding: 10px 8px; color: #222222;">High precision, crowds</td></tr>
<tr style="background: #ffffff;"><td style="padding: 10px 8px; color: #222222;"><strong>RetinaFace-MobileNet</strong></td><td style="padding: 10px 8px; color: #222222;">2019</td><td style="padding: 10px 8px; color: #222222;">Deng et al.</td><td style="padding: 10px 8px; color: #222222;">MobileNet backbone</td><td style="padding: 10px 8px; color: #222222;">94.8/93.8/87.2</td><td style="padding: 10px 8px; color: #222222;">40-60 FPS</td><td style="padding: 10px 8px; color: #222222;">~2 MB</td><td style="padding: 10px 8px; color: #222222;">Balance precision/speed</td></tr>
<tr style="background: #f0f0f0;"><td style="padding: 10px 8px; color: #222222;"><strong>SCRFD-10GF</strong></td><td style="padding: 10px 8px; color: #222222;">2021</td><td style="padding: 10px 8px; color: #222222;">InsightFace Team</td><td style="padding: 10px 8px; color: #222222;">Architecture search optimized</td><td style="padding: 10px 8px; color: #222222;">96.1/95.3/90.1</td><td style="padding: 10px 8px; color: #222222;">50-70 FPS</td><td style="padding: 10px 8px; color: #222222;">~15 MB</td><td style="padding: 10px 8px; color: #222222;">Production, state-of-art</td></tr>
<tr style="background: #ffffff;"><td style="padding: 10px 8px; color: #222222;"><strong>SCRFD-500MF</strong></td><td style="padding: 10px 8px; color: #222222;">2021</td><td style="padding: 10px 8px; color: #222222;">InsightFace Team</td><td style="padding: 10px 8px; color: #222222;">Tiny variant</td><td style="padding: 10px 8px; color: #222222;">90.6/88.2/68.5</td><td style="padding: 10px 8px; color: #222222;">200+ FPS</td><td style="padding: 10px 8px; color: #222222;">~0.6 MB</td><td style="padding: 10px 8px; color: #222222;">Edge devices, mobile</td></tr>
<tr style="background: #f0f0f0;"><td style="padding: 10px 8px; color: #222222;"><strong>YuNet</strong></td><td style="padding: 10px 8px; color: #222222;">2023</td><td style="padding: 10px 8px; color: #222222;">OpenCV (Wu, Peng)</td><td style="padding: 10px 8px; color: #222222;">Lightweight CNN</td><td style="padding: 10px 8px; color: #222222;">~93% overall</td><td style="padding: 10px 8px; color: #222222;">Very Fast</td><td style="padding: 10px 8px; color: #222222;">75 KB</td><td style="padding: 10px 8px; color: #222222;">Edge, embedded systems</td></tr>
<tr style="background: #ffffff;"><td style="padding: 10px 8px; color: #222222;"><strong>BlazeFace</strong></td><td style="padding: 10px 8px; color: #222222;">2019</td><td style="padding: 10px 8px; color: #222222;">Google (MediaPipe)</td><td style="padding: 10px 8px; color: #222222;">Mobile-optimized SSD</td><td style="padding: 10px 8px; color: #222222;">~85/80/55</td><td style="padding: 10px 8px; color: #222222;">200+ (mobile CPU)</td><td style="padding: 10px 8px; color: #222222;">~0.1 MB</td><td style="padding: 10px 8px; color: #222222;">Mobile, real-time</td></tr>
<tr style="background: #f0f0f0;"><td style="padding: 10px 8px; color: #222222;"><strong>Haar Cascades</strong></td><td style="padding: 10px 8px; color: #222222;">2001</td><td style="padding: 10px 8px; color: #222222;">Viola & Jones</td><td style="padding: 10px 8px; color: #222222;">AdaBoost + Haar features</td><td style="padding: 10px 8px; color: #222222;">~70% (controlled)</td><td style="padding: 10px 8px; color: #222222;">Very Fast (CPU)</td><td style="padding: 10px 8px; color: #222222;">~1 MB</td><td style="padding: 10px 8px; color: #222222;">Legacy, education</td></tr>
<tr style="background: #ffffff;"><td style="padding: 10px 8px; color: #222222;"><strong>YOLOv8-Face</strong></td><td style="padding: 10px 8px; color: #222222;">2023</td><td style="padding: 10px 8px; color: #222222;">Ultralytics</td><td style="padding: 10px 8px; color: #222222;">YOLO adapted</td><td style="padding: 10px 8px; color: #222222;">~92/90/78</td><td style="padding: 10px 8px; color: #222222;">100+ FPS</td><td style="padding: 10px 8px; color: #222222;">~6 MB</td><td style="padding: 10px 8px; color: #222222;">General applications</td></tr>
<tr style="background: #f0f0f0;"><td style="padding: 10px 8px; color: #222222;"><strong>DSFD</strong></td><td style="padding: 10px 8px; color: #222222;">2019</td><td style="padding: 10px 8px; color: #222222;">Li et al. (Tencent)</td><td style="padding: 10px 8px; color: #222222;">Dual-shot + FPN</td><td style="padding: 10px 8px; color: #222222;">96.6/95.7/90.4</td><td style="padding: 10px 8px; color: #222222;">10-15 FPS</td><td style="padding: 10px 8px; color: #222222;">~120 MB</td><td style="padding: 10px 8px; color: #222222;">Maximum precision</td></tr>
<tr style="background: #ffffff;"><td style="padding: 10px 8px; color: #222222;"><strong>CenterFace</strong></td><td style="padding: 10px 8px; color: #222222;">2019</td><td style="padding: 10px 8px; color: #222222;">Xu et al.</td><td style="padding: 10px 8px; color: #222222;">Anchor-free</td><td style="padding: 10px 8px; color: #222222;">~92% overall</td><td style="padding: 10px 8px; color: #222222;">Fast</td><td style="padding: 10px 8px; color: #222222;">~7 MB</td><td style="padding: 10px 8px; color: #222222;">Lightweight detection</td></tr>
</tbody>
</table>
</div>

<!-- ═══════════════════════════════════════════════════════════════════════════ -->
<!-- RECOGNITION MODELS TABLE -->
<!-- ═══════════════════════════════════════════════════════════════════════════ -->

<h2 style="font-weight: 300; margin: 40px 0 20px; color: #111; border-bottom: 1px solid #444; padding-bottom: 10px;">Face Recognition Models</h2>

<div style="overflow-x: auto;">
<table style="width: 100%; border-collapse: collapse; margin-bottom: 30px; font-size: 0.85em; background: #f5f5f5;">
<thead>
<tr style="background: #e0e0e0;">
<th style="padding: 12px 8px; text-align: left; color: #111; border-bottom: 2px solid #ccc;">Model</th>
<th style="padding: 12px 8px; text-align: left; color: #111; border-bottom: 2px solid #ccc;">Year</th>
<th style="padding: 12px 8px; text-align: left; color: #111; border-bottom: 2px solid #ccc;">Authors</th>
<th style="padding: 12px 8px; text-align: left; color: #111; border-bottom: 2px solid #ccc;">Architecture</th>
<th style="padding: 12px 8px; text-align: left; color: #111; border-bottom: 2px solid #ccc;">Embedding</th>
<th style="padding: 12px 8px; text-align: left; color: #111; border-bottom: 2px solid #ccc;">Training Data</th>
<th style="padding: 12px 8px; text-align: left; color: #111; border-bottom: 2px solid #ccc;">LFW Acc.</th>
<th style="padding: 12px 8px; text-align: left; color: #111; border-bottom: 2px solid #ccc;">Loss Function</th>
</tr>
</thead>
<tbody>
<tr style="background: #ffffff;"><td style="padding: 10px 8px; color: #222222;"><strong>FaceNet</strong></td><td style="padding: 10px 8px; color: #222222;">2015</td><td style="padding: 10px 8px; color: #222222;">Schroff et al. (Google)</td><td style="padding: 10px 8px; color: #222222;">Inception-ResNet / ZF-Net</td><td style="padding: 10px 8px; color: #222222;">128D / 512D</td><td style="padding: 10px 8px; color: #222222;">VGGFace2 (3.3M imgs)</td><td style="padding: 10px 8px; color: #222222;">99.63%</td><td style="padding: 10px 8px; color: #222222;">Triplet Loss</td></tr>
<tr style="background: #f0f0f0;"><td style="padding: 10px 8px; color: #222222;"><strong>ArcFace</strong></td><td style="padding: 10px 8px; color: #222222;">2019</td><td style="padding: 10px 8px; color: #222222;">Deng et al. (InsightFace)</td><td style="padding: 10px 8px; color: #222222;">ResNet-100</td><td style="padding: 10px 8px; color: #222222;">512D</td><td style="padding: 10px 8px; color: #222222;">MS1MV2 (5.8M, 85K ids)</td><td style="padding: 10px 8px; color: #222222;">99.83%</td><td style="padding: 10px 8px; color: #222222;">Additive Angular Margin</td></tr>
<tr style="background: #ffffff;"><td style="padding: 10px 8px; color: #222222;"><strong>DeepFace</strong></td><td style="padding: 10px 8px; color: #222222;">2014</td><td style="padding: 10px 8px; color: #222222;">Taigman et al. (Facebook)</td><td style="padding: 10px 8px; color: #222222;">9-layer CNN + 3D align</td><td style="padding: 10px 8px; color: #222222;">512D</td><td style="padding: 10px 8px; color: #222222;">SFC (4.4M, 4K ids)</td><td style="padding: 10px 8px; color: #222222;">97.35%</td><td style="padding: 10px 8px; color: #222222;">Softmax + Metric</td></tr>
<tr style="background: #f0f0f0;"><td style="padding: 10px 8px; color: #222222;"><strong>VGG-Face</strong></td><td style="padding: 10px 8px; color: #222222;">2015</td><td style="padding: 10px 8px; color: #222222;">Parkhi et al. (Oxford)</td><td style="padding: 10px 8px; color: #222222;">VGG-16</td><td style="padding: 10px 8px; color: #222222;">4096D</td><td style="padding: 10px 8px; color: #222222;">VGGFace (2.6M imgs)</td><td style="padding: 10px 8px; color: #222222;">~98%</td><td style="padding: 10px 8px; color: #222222;">Triplet Loss</td></tr>
<tr style="background: #ffffff;"><td style="padding: 10px 8px; color: #222222;"><strong>SFace</strong></td><td style="padding: 10px 8px; color: #222222;">2021</td><td style="padding: 10px 8px; color: #222222;">Zhong et al.</td><td style="padding: 10px 8px; color: #222222;">MobileFaceNet-like</td><td style="padding: 10px 8px; color: #222222;">128D</td><td style="padding: 10px 8px; color: #222222;">MS-Celeb-1M cleaned</td><td style="padding: 10px 8px; color: #222222;">99.60%</td><td style="padding: 10px 8px; color: #222222;">Sigmoid-Constrained</td></tr>
<tr style="background: #f0f0f0;"><td style="padding: 10px 8px; color: #222222;"><strong>CosFace</strong></td><td style="padding: 10px 8px; color: #222222;">2018</td><td style="padding: 10px 8px; color: #222222;">Wang et al.</td><td style="padding: 10px 8px; color: #222222;">ResNet variants</td><td style="padding: 10px 8px; color: #222222;">512D</td><td style="padding: 10px 8px; color: #222222;">CASIA-WebFace</td><td style="padding: 10px 8px; color: #222222;">99.73%</td><td style="padding: 10px 8px; color: #222222;">Large Margin Cosine</td></tr>
</tbody>
</table>
</div>

<!-- ═══════════════════════════════════════════════════════════════════════════ -->
<!-- COMPANIES SECTION -->
<!-- ═══════════════════════════════════════════════════════════════════════════ -->

<h2 style="font-weight: 300; margin: 40px 0 20px; color: #111; border-bottom: 1px solid #444; padding-bottom: 10px;">Companies & Commercial Platforms</h2>

<div style="background: #f5f5f5; padding: 20px; border-radius: 8px; margin-bottom: 20px; border-left: 3px solid #ff4444;">
<h3 style="color: #ff6b6b; margin-top: 0;">Clearview AI</h3>
<p style="color: #444; margin-bottom: 10px;">
Clearview AI has built the largest known facial recognition database, with <strong>30-60+ billion images</strong>
scraped from the internet without consent. The company sells its services primarily to law enforcement and
government agencies.
</p>
<p style="color: #555; font-size: 0.9em;">
In 2024, the Dutch Data Protection Authority fined Clearview AI <strong>30.5 million euros</strong> for creating
an "illegal" database through social media scraping without user consent. The company has been repeatedly
criticized by civil rights organizations and multiple European countries.
</p>
</div>

<div style="display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-bottom: 30px;">
<div style="background: #f5f5f5; padding: 20px; border-radius: 8px;">
<h4 style="color: #4a9eff; margin-top: 0;">Microsoft Azure Face API</h4>
<p style="color: #555; font-size: 0.9em;">Detection, verification, identification, and attribute analysis. Evaluated in Gender Shades study - significant biases identified.</p>
</div>
<div style="background: #f5f5f5; padding: 20px; border-radius: 8px;">
<h4 style="color: #ff9944; margin-top: 0;">Amazon Rekognition</h4>
<p style="color: #555; font-size: 0.9em;">Detection, emotion analysis, "Face Liveness" for spoofing detection. After public pressure, Amazon implemented a moratorium on selling to police.</p>
</div>
<div style="background: #f5f5f5; padding: 20px; border-radius: 8px;">
<h4 style="color: #888; margin-top: 0;">IBM Watson Visual Recognition</h4>
<p style="color: #555; font-size: 0.9em;">Showed most severe biases in Gender Shades (34.7% error for dark-skinned women). <strong>IBM announced exit from general-purpose facial recognition market.</strong></p>
</div>
<div style="background: #f5f5f5; padding: 20px; border-radius: 8px;">
<h4 style="color: #66bb6a; margin-top: 0;">AlgoFace</h4>
<p style="color: #555; font-size: 0.9em;">Ethical alternative focused on privacy and edge processing. 2D FLT can process up to 1,000 FPS completely on-device without cloud storage.</p>
</div>
</div>

<!-- ═══════════════════════════════════════════════════════════════════════════ -->
<!-- DATASETS SECTION -->
<!-- ═══════════════════════════════════════════════════════════════════════════ -->

<h2 style="font-weight: 300; margin: 40px 0 20px; color: #111; border-bottom: 1px solid #444; padding-bottom: 10px;">Training Datasets</h2>

<div style="background: #f5f5f5; padding: 20px; border-radius: 8px; margin-bottom: 20px; border-left: 3px solid #ffd700;">
<h3 style="color: #ffd700; margin-top: 0;">WIDER FACE - The Industry Standard</h3>
<p style="color: #444; margin-bottom: 15px;">
The standard benchmark for evaluating face detectors. Created by Chinese University of Hong Kong in 2016.
</p>
<ul style="color: #555; font-size: 0.9em; margin: 0; padding-left: 20px;">
<li><strong>32,203 images</strong> with <strong>393,703 annotated faces</strong> from 61 event categories</li>
<li>Split: Train (40%), Validation (10%), Test (50%)</li>
<li>Three difficulty levels: <strong>Easy</strong> (large, frontal), <strong>Medium</strong> (moderate pose/occlusion), <strong>Hard</strong> (tiny faces, extreme poses, severe occlusions)</li>
<li>A detector that works well on WIDER FACE works well in real life</li>
</ul>
</div>

<div style="overflow-x: auto;">
<table style="width: 100%; border-collapse: collapse; margin-bottom: 30px; font-size: 0.85em; background: #f5f5f5;">
<thead>
<tr style="background: #e0e0e0;">
<th style="padding: 12px 8px; text-align: left; color: #111; border-bottom: 2px solid #ccc;">Dataset</th>
<th style="padding: 12px 8px; text-align: left; color: #111; border-bottom: 2px solid #ccc;">Year</th>
<th style="padding: 12px 8px; text-align: left; color: #111; border-bottom: 2px solid #ccc;">Images</th>
<th style="padding: 12px 8px; text-align: left; color: #111; border-bottom: 2px solid #ccc;">Faces/IDs</th>
<th style="padding: 12px 8px; text-align: left; color: #111; border-bottom: 2px solid #ccc;">Purpose</th>
<th style="padding: 12px 8px; text-align: left; color: #111; border-bottom: 2px solid #ccc;">Description</th>
</tr>
</thead>
<tbody>
<tr style="background: #ffffff;"><td style="padding: 10px 8px; color: #222222;"><strong>WIDER FACE</strong></td><td style="padding: 10px 8px; color: #222222;">2016</td><td style="padding: 10px 8px; color: #222222;">32,203</td><td style="padding: 10px 8px; color: #222222;">393,703 faces</td><td style="padding: 10px 8px; color: #222222;">Detection benchmark</td><td style="padding: 10px 8px; color: #222222;">Industry standard. Easy/Medium/Hard from 61 event categories.</td></tr>
<tr style="background: #f0f0f0;"><td style="padding: 10px 8px; color: #222222;"><strong>LFW</strong></td><td style="padding: 10px 8px; color: #222222;">2007</td><td style="padding: 10px 8px; color: #222222;">13,233</td><td style="padding: 10px 8px; color: #222222;">5,749 identities</td><td style="padding: 10px 8px; color: #222222;">Verification benchmark</td><td style="padding: 10px 8px; color: #222222;">Labeled Faces in the Wild. Standard verification benchmark.</td></tr>
<tr style="background: #ffffff;"><td style="padding: 10px 8px; color: #222222;"><strong>VGGFace2</strong></td><td style="padding: 10px 8px; color: #222222;">2018</td><td style="padding: 10px 8px; color: #222222;">3.31M</td><td style="padding: 10px 8px; color: #222222;">9,131 identities</td><td style="padding: 10px 8px; color: #222222;">Recognition training</td><td style="padding: 10px 8px; color: #222222;">Large-scale with pose, age, illumination variation.</td></tr>
<tr style="background: #f0f0f0;"><td style="padding: 10px 8px; color: #222222;"><strong>MS-Celeb-1M / MS1MV2</strong></td><td style="padding: 10px 8px; color: #222222;">2016</td><td style="padding: 10px 8px; color: #222222;">10M / 5.8M</td><td style="padding: 10px 8px; color: #222222;">100K / 85K ids</td><td style="padding: 10px 8px; color: #222222;">Large-scale training</td><td style="padding: 10px 8px; color: #222222;">MS1MV2 is cleaned version used for ArcFace.</td></tr>
<tr style="background: #ffffff;"><td style="padding: 10px 8px; color: #222222;"><strong>CelebA</strong></td><td style="padding: 10px 8px; color: #222222;">2015</td><td style="padding: 10px 8px; color: #222222;">202,599</td><td style="padding: 10px 8px; color: #222222;">10,177 identities</td><td style="padding: 10px 8px; color: #222222;">Attributes + landmarks</td><td style="padding: 10px 8px; color: #222222;">40 binary attributes and 5 landmarks per face.</td></tr>
<tr style="background: #f0f0f0;"><td style="padding: 10px 8px; color: #222222;"><strong>FDDB</strong></td><td style="padding: 10px 8px; color: #222222;">2010</td><td style="padding: 10px 8px; color: #222222;">2,845</td><td style="padding: 10px 8px; color: #222222;">5,171 faces</td><td style="padding: 10px 8px; color: #222222;">Detection evaluation</td><td style="padding: 10px 8px; color: #222222;">Face Detection Dataset and Benchmark (UMass). Ellipse annotations.</td></tr>
<tr style="background: #ffffff;"><td style="padding: 10px 8px; color: #222222;"><strong>AFLW</strong></td><td style="padding: 10px 8px; color: #222222;">2011</td><td style="padding: 10px 8px; color: #222222;">25,993</td><td style="padding: 10px 8px; color: #222222;">25,993 faces</td><td style="padding: 10px 8px; color: #222222;">Landmark detection</td><td style="padding: 10px 8px; color: #222222;">Up to 21 landmarks per face from Flickr.</td></tr>
<tr style="background: #f0f0f0;"><td style="padding: 10px 8px; color: #222222;"><strong>MAFA</strong></td><td style="padding: 10px 8px; color: #222222;">2017</td><td style="padding: 10px 8px; color: #222222;">30,811</td><td style="padding: 10px 8px; color: #222222;">35,806 occluded</td><td style="padding: 10px 8px; color: #222222;">Masked faces</td><td style="padding: 10px 8px; color: #222222;">Faces with masks/occlusions. COVID-era relevance.</td></tr>
</tbody>
</table>
</div>

<!-- ═══════════════════════════════════════════════════════════════════════════ -->
<!-- GENDER SHADES & BIAS STUDIES -->
<!-- ═══════════════════════════════════════════════════════════════════════════ -->

<h2 style="font-weight: 300; margin: 40px 0 20px; color: #111; border-bottom: 1px solid #444; padding-bottom: 10px;">Gender Shades Study & Algorithmic Justice League</h2>

<div style="background: #f5f5f5; padding: 20px; border-radius: 8px; margin-bottom: 20px;">
<p style="color: #444; margin-bottom: 15px;">
<strong>Joy Buolamwini</strong>, MIT Media Lab researcher and founder of the <strong>Algorithmic Justice League</strong>
(ajl.org), discovered algorithmic bias personally: her face wasn't detected by commercial systems until she wore
a white mask. This experience originated the <strong>Gender Shades study (2018)</strong>, co-authored with Timnit Gebru.
</p>

<h4 style="color: #ff6b6b; margin-bottom: 10px;">Methodology</h4>
<p style="color: #555; font-size: 0.9em; margin-bottom: 15px;">
Used <strong>Pilot Parliaments Benchmark</strong>: 1,270 images of parliamentarians from 6 countries
(3 African: Senegal, South Africa, Rwanda; 3 European: Iceland, Finland, Sweden), classifying skin tones
according to the Fitzpatrick scale (I-VI).
</p>

<h4 style="color: #ff6b6b; margin-bottom: 10px;">Critical Findings</h4>
<div style="display: grid; grid-template-columns: repeat(2, 1fr); gap: 15px;">
<div style="background: #f0f0f0; padding: 15px; border-radius: 5px; text-align: center;">
<div style="font-size: 2em; color: #66bb6a; font-weight: bold;">0.0-0.8%</div>
<div style="color: #555; font-size: 0.85em;">Error rate: Light-skinned males</div>
</div>
<div style="background: #f0f0f0; padding: 15px; border-radius: 5px; text-align: center;">
<div style="font-size: 2em; color: #ff6b6b; font-weight: bold;">20.8-34.7%</div>
<div style="color: #555; font-size: 0.85em;">Error rate: Dark-skinned females</div>
</div>
<div style="background: #f0f0f0; padding: 15px; border-radius: 5px; text-align: center;">
<div style="font-size: 2em; color: #ff4444; font-weight: bold;">up to 46.8%</div>
<div style="color: #555; font-size: 0.85em;">Fitzpatrick VI females (darkest tone) - practically random</div>
</div>
<div style="background: #f0f0f0; padding: 15px; border-radius: 5px; text-align: center;">
<div style="font-size: 2em; color: #4a9eff; font-weight: bold;">66-189 days</div>
<div style="color: #555; font-size: 0.85em;">Time for IBM/Microsoft to significantly reduce bias after study</div>
</div>
</div>
</div>

<!-- ═══════════════════════════════════════════════════════════════════════════ -->
<!-- NIST FRVT -->
<!-- ═══════════════════════════════════════════════════════════════════════════ -->

<h2 style="font-weight: 300; margin: 40px 0 20px; color: #111; border-bottom: 1px solid #444; padding-bottom: 10px;">NIST FRVT: The Most Exhaustive Audit</h2>

<div style="background: #f5f5f5; padding: 20px; border-radius: 8px; margin-bottom: 20px;">
<p style="color: #444; margin-bottom: 15px;">
The <strong>NISTIR 8280</strong> report (December 2019) evaluated <strong>189 algorithms</strong> from 99 developers
using <strong>18.27 million images</strong> of 8.49 million people.
</p>

<h4 style="color: #ff6b6b; margin-bottom: 10px;">Key Conclusions</h4>
<ul style="color: #555; font-size: 0.9em; margin: 0; padding-left: 20px;">
<li><strong>African and Asian faces:</strong> 10 to 100 times more false positives than Caucasian</li>
<li><strong>African-American women:</strong> Highest error rates in one-to-many searches</li>
<li><strong>Native Americans:</strong> Highest false positive rates among US-developed algorithms</li>
<li><strong>Notable exception:</strong> Algorithms developed in Asian countries showed no dramatic disparities between Asian and Caucasian faces - evidence that training data diversity produces more equitable results</li>
</ul>
</div>

<h4 style="color: #111; margin-bottom: 15px;">Causes of Bias</h4>
<div style="display: grid; grid-template-columns: repeat(2, 1fr); gap: 15px; margin-bottom: 30px;">
<div style="background: #f0f0f0; padding: 15px; border-radius: 5px;">
<strong style="color: #ff9944;">Non-diverse training data</strong>
<p style="color: #555; font-size: 0.85em; margin: 5px 0 0;">Historical datasets overrepresent white males and underrepresent minorities</p>
</div>
<div style="background: #f0f0f0; padding: 15px; border-radius: 5px;">
<strong style="color: #ff9944;">Differential image quality</strong>
<p style="color: #555; font-size: 0.85em; margin: 5px 0 0;">Dark-skinned people tend to have lower quality images due to camera settings optimized for light skin</p>
</div>
<div style="background: #f0f0f0; padding: 15px; border-radius: 5px;">
<strong style="color: #ff9944;">Geographic development bias</strong>
<p style="color: #555; font-size: 0.85em; margin: 5px 0 0;">Algorithms tend to work better with the demographics of the country where they're developed</p>
</div>
<div style="background: #f0f0f0; padding: 15px; border-radius: 5px;">
<strong style="color: #ff9944;">Threshold configuration</strong>
<p style="color: #555; font-size: 0.85em; margin: 5px 0 0;">Decision thresholds can amplify demographic disparities</p>
</div>
</div>

<!-- ═══════════════════════════════════════════════════════════════════════════ -->
<!-- WRONGFUL ARRESTS -->
<!-- ═══════════════════════════════════════════════════════════════════════════ -->

<h2 style="font-weight: 300; margin: 40px 0 20px; color: #111; border-bottom: 1px solid #444; padding-bottom: 10px;">Documented Wrongful Arrests</h2>

<div style="background: #fff5f5; padding: 20px; border-radius: 8px; margin-bottom: 15px; border-left: 3px solid #ff4444;">
<h4 style="color: #ff6b6b; margin-top: 0;">Robert Williams (Detroit, 2020)</h4>
<p style="color: #444; font-size: 0.9em; margin-bottom: 10px;">
First publicly documented wrongful arrest by facial recognition in the USA. Detained in front of his wife and daughters
for a watch robbery he didn't commit. The DataWorks Plus system identified him as the <strong>ninth best candidate</strong>
in search results, and police used an expired driver's license photo. Williams had a verifiable alibi on Facebook Live.
</p>
<p style="color: #555; font-size: 0.85em;">
<strong>Result:</strong> 30 hours detention; case dismissed; <strong>$300,000 settlement in 2024</strong> with policy reforms
prohibiting arrests based solely on FRT. Detroit police chief admitted facial recognition misidentified suspects in
<strong>96% of cases</strong>.
</p>
</div>

<div style="background: #fff5f5; padding: 20px; border-radius: 8px; margin-bottom: 15px; border-left: 3px solid #ff4444;">
<h4 style="color: #ff6b6b; margin-top: 0;">Nijeer Parks (New Jersey, 2019)</h4>
<p style="color: #444; font-size: 0.9em;">
Accused of stealing $39 in candy based on a blurry photo from a fake driver's license. Parks had never had a license
and was 30 miles from the location. Spent <strong>10 days detained</strong> before the case was dismissed.
</p>
</div>

<div style="background: #fff5f5; padding: 20px; border-radius: 8px; margin-bottom: 15px; border-left: 3px solid #ff4444;">
<h4 style="color: #ff6b6b; margin-top: 0;">Porcha Woodruff (Detroit, 2023)</h4>
<p style="color: #444; font-size: 0.9em;">
First known woman wrongfully arrested by FRT. <strong>Eight months pregnant</strong>, detained by six officers in front
of her 6 and 12 year old daughters. Police used an 8-year-old mugshot. <strong>Suffered contractions in jail.</strong>
</p>
</div>

<p style="background: #ffebee; padding: 15px; border-radius: 5px; color: #c62828; font-weight: bold; text-align: center;">
All six people known to be falsely accused through facial recognition have been Black.
</p>

<!-- ═══════════════════════════════════════════════════════════════════════════ -->
<!-- REGULATORY FRAMEWORK -->
<!-- ═══════════════════════════════════════════════════════════════════════════ -->

<h2 style="font-weight: 300; margin: 40px 0 20px; color: #111; border-bottom: 1px solid #444; padding-bottom: 10px;">Regulatory Framework</h2>

<h3 style="color: #4a9eff; margin-bottom: 15px;">GDPR and Biometric Data</h3>
<p style="color: #444; margin-bottom: 15px;">
Article 9 of GDPR classifies biometric data as a "special category" with general processing prohibition, except under specific conditions:
explicit consent (free, specific, informed), substantial public interest defined by law, or protection of vital interests.
</p>

<h3 style="color: #4a9eff; margin-bottom: 15px;">EU AI Act (effective August 2024)</h3>
<p style="color: #444; margin-bottom: 15px;">
Regulation (EU) 2024/1689 establishes the first comprehensive legal framework for AI in the world.
</p>

<h4 style="color: #ff6b6b; margin-bottom: 10px;">Prohibited Practices (effective February 2025):</h4>
<ul style="color: #555; font-size: 0.9em; margin-bottom: 20px; padding-left: 20px;">
<li>Untargeted scraping of facial images from internet/CCTV</li>
<li>Real-time remote biometric identification in public spaces (with exceptions)</li>
<li>Emotion inference in workplaces and education</li>
<li>Biometric categorization based on sensitive characteristics</li>
</ul>

<h4 style="color: #66bb6a; margin-bottom: 10px;">Law Enforcement Exceptions (strictly limited):</h4>
<ul style="color: #555; font-size: 0.9em; margin-bottom: 20px; padding-left: 20px;">
<li>Search for missing persons or trafficking victims</li>
<li>Prevention of imminent terrorist threats</li>
<li>Identification of serious crime suspects (with judicial authorization)</li>
</ul>

<h3 style="color: #4a9eff; margin-bottom: 15px;">US Municipal Bans</h3>
<div style="overflow-x: auto;">
<table style="width: 100%; border-collapse: collapse; margin-bottom: 30px; font-size: 0.85em; background: #f5f5f5;">
<thead>
<tr style="background: #e0e0e0;">
<th style="padding: 12px 8px; text-align: left; color: #111; border-bottom: 2px solid #ccc;">City/State</th>
<th style="padding: 12px 8px; text-align: left; color: #111; border-bottom: 2px solid #ccc;">Date</th>
<th style="padding: 12px 8px; text-align: left; color: #111; border-bottom: 2px solid #ccc;">Scope</th>
</tr>
</thead>
<tbody>
<tr style="background: #ffffff;"><td style="padding: 10px 8px; color: #222222;"><strong>San Francisco</strong></td><td style="padding: 10px 8px; color: #222222;">May 2019</td><td style="padding: 10px 8px; color: #222222;">First city; prohibits municipal use (except federal airport)</td></tr>
<tr style="background: #f0f0f0;"><td style="padding: 10px 8px; color: #222222;"><strong>Portland, Oregon</strong></td><td style="padding: 10px 8px; color: #222222;">Sept 2020</td><td style="padding: 10px 8px; color: #222222;">Broadest: includes private sector (stores, restaurants, hotels)</td></tr>
<tr style="background: #ffffff;"><td style="padding: 10px 8px; color: #222222;"><strong>Boston</strong></td><td style="padding: 10px 8px; color: #222222;">June 2020</td><td style="padding: 10px 8px; color: #222222;">Second major city; prohibits government use</td></tr>
<tr style="background: #f0f0f0;"><td style="padding: 10px 8px; color: #222222;"><strong>Illinois (BIPA)</strong></td><td style="padding: 10px 8px; color: #222222;">Active</td><td style="padding: 10px 8px; color: #222222;">Requires written consent; private right of action; strictest US law</td></tr>
</tbody>
</table>
</div>
<p style="color: #555; font-size: 0.9em;">15 US states now have laws limiting police use of FRT.</p>

<!-- ═══════════════════════════════════════════════════════════════════════════ -->
<!-- CLEARVIEW AI FINES -->
<!-- ═══════════════════════════════════════════════════════════════════════════ -->

<h2 style="font-weight: 300; margin: 40px 0 20px; color: #111; border-bottom: 1px solid #444; padding-bottom: 10px;">Clearview AI: European Fines</h2>

<div style="overflow-x: auto;">
<table style="width: 100%; border-collapse: collapse; margin-bottom: 20px; font-size: 0.85em; background: #f5f5f5;">
<thead>
<tr style="background: #e0e0e0;">
<th style="padding: 12px 8px; text-align: left; color: #111; border-bottom: 2px solid #ccc;">Country</th>
<th style="padding: 12px 8px; text-align: left; color: #111; border-bottom: 2px solid #ccc;">Authority</th>
<th style="padding: 12px 8px; text-align: left; color: #111; border-bottom: 2px solid #ccc;">Fine</th>
<th style="padding: 12px 8px; text-align: left; color: #111; border-bottom: 2px solid #ccc;">Date</th>
</tr>
</thead>
<tbody>
<tr style="background: #ffffff;"><td style="padding: 10px 8px; color: #222222;">Italy</td><td style="padding: 10px 8px; color: #222222;">Garante</td><td style="padding: 10px 8px; color: #222222;">20M euros</td><td style="padding: 10px 8px; color: #222222;">Feb 2022</td></tr>
<tr style="background: #f0f0f0;"><td style="padding: 10px 8px; color: #222222;">Greece</td><td style="padding: 10px 8px; color: #222222;">Hellenic DPA</td><td style="padding: 10px 8px; color: #222222;">20M euros</td><td style="padding: 10px 8px; color: #222222;">Jul 2022</td></tr>
<tr style="background: #ffffff;"><td style="padding: 10px 8px; color: #222222;">France</td><td style="padding: 10px 8px; color: #222222;">CNIL</td><td style="padding: 10px 8px; color: #222222;">20M + 5.2M euros</td><td style="padding: 10px 8px; color: #222222;">Oct 2022 / May 2023</td></tr>
<tr style="background: #f0f0f0;"><td style="padding: 10px 8px; color: #222222;">Netherlands</td><td style="padding: 10px 8px; color: #222222;">DPA</td><td style="padding: 10px 8px; color: #222222;">30.5M euros</td><td style="padding: 10px 8px; color: #222222;">Sept 2024</td></tr>
<tr style="background: #ffffff;"><td style="padding: 10px 8px; color: #ffd700;"><strong>Total</strong></td><td style="padding: 10px 8px; color: #222222;">-</td><td style="padding: 10px 8px; color: #ffd700;"><strong>~100M+ euros</strong></td><td style="padding: 10px 8px; color: #222222;">-</td></tr>
</tbody>
</table>
</div>
<p style="color: #c62828; font-size: 0.9em;">
<strong>Enforcement problem:</strong> A joint investigation found Clearview has not paid any European fine.
Greek authorities attempted to notify the company via New York consulate in September 2024 - "no representative appeared."
</p>

<p style="color: #444; font-size: 0.9em; margin-top: 15px;">
<strong>ACLU Agreement (USA, May 2022):</strong> Permanent national prohibition on selling database to private companies
and individuals; 5-year prohibition on sales to any Illinois entity; end to free trial accounts for individual police officers.
In March 2025, a <strong>$51.75 million</strong> class action settlement was approved.
</p>

<!-- ═══════════════════════════════════════════════════════════════════════════ -->
<!-- COUNTER-SURVEILLANCE -->
<!-- ═══════════════════════════════════════════════════════════════════════════ -->

<h2 style="font-weight: 300; margin: 40px 0 20px; color: #111; border-bottom: 1px solid #444; padding-bottom: 10px;">Counter-Surveillance & Anti-Recognition Techniques</h2>

<div style="display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-bottom: 30px;">

<div style="background: #f5f5f5; padding: 20px; border-radius: 8px;">
<h4 style="color: #9b59b6; margin-top: 0;">CV Dazzle</h4>
<p style="color: #555; font-size: 0.9em; margin-bottom: 10px;">
Developed by Adam Harvey in 2010 as NYU thesis, inspired by WWI ship "dazzle" camouflage. Uses makeup and hairstyles
to break visual continuity algorithms need: occlusion of key features (nasal bridge, cheekbones), contrast inversion,
symmetry breaking with asymmetric patterns.
</p>
<p style="color: #c62828; font-size: 0.85em;">
<strong>Warning:</strong> Looks 1-5 (2010-2016) were designed for Haar cascade and are obsolete. Looks 6-7 (2020)
address CNNs but require constant updates as algorithms evolve.
</p>
</div>

<div style="background: #f5f5f5; padding: 20px; border-radius: 8px;">
<h4 style="color: #3498db; margin-top: 0;">Fawkes (University of Chicago)</h4>
<p style="color: #555; font-size: 0.9em; margin-bottom: 10px;">
Performs pixel-level modifications imperceptible to the human eye that "poison" facial recognition models.
"Cloaked" photos teach models a distorted version of your face. When someone tries to identify you with an
unmodified photo, the model fails.
</p>
<p style="color: #555; font-size: 0.85em;">
<strong>Effectiveness:</strong> 100% against Microsoft Azure, Amazon Rekognition, and Face++ in 2020 tests.
<br><strong>Limitations:</strong> Doesn't protect against models already trained with your uncloaked photos.
</p>
</div>

<div style="background: #f5f5f5; padding: 20px; border-radius: 8px;">
<h4 style="color: #e74c3c; margin-top: 0;">LowKey (University of Maryland)</h4>
<p style="color: #555; font-size: 0.9em;">
Claims to outperform Fawkes. Reduced Amazon Rekognition and Azure Face accuracy to <strong>less than 1%</strong>
in their tests. Available as a web tool at lowkey.umiacs.umd.edu.
</p>
</div>

<div style="background: #f5f5f5; padding: 20px; border-radius: 8px;">
<h4 style="color: #27ae60; margin-top: 0;">Reflectacles</h4>
<p style="color: #555; font-size: 0.9em;">
Glasses that block 75-95% of near-infrared radiation, defeating 3D facial mapping (like iPhone Face ID).
Lenses block IR; reflective frames return light to sensors.
<br><strong>Principle:</strong> FaceID first "looks" for eyes. If no eyes detected, it won't send the 30,000 infrared lasers for 3D analysis.
</p>
</div>

</div>

<!-- ═══════════════════════════════════════════════════════════════════════════ -->
<!-- ART & ACTIVISM -->
<!-- ═══════════════════════════════════════════════════════════════════════════ -->

<h2 style="font-weight: 300; margin: 40px 0 20px; color: #111; border-bottom: 1px solid #444; padding-bottom: 10px;">Art & Activism</h2>

<div style="display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 15px; margin-bottom: 30px;">
<div style="background: #f5f5f5; padding: 20px; border-radius: 8px;">
<h4 style="color: #e91e63; margin-top: 0;">Leo Selvaggio - URME Surveillance</h4>
<p style="color: #555; font-size: 0.85em;">
Photorealistic 3D masks of Selvaggio's face ($200) that transfer his identity to the wearer,
creating "identity contamination" in databases.
</p>
</div>
<div style="background: #f5f5f5; padding: 20px; border-radius: 8px;">
<h4 style="color: #9c27b0; margin-top: 0;">Zach Blas - Facial Weaponization Suite</h4>
<p style="color: #555; font-size: 0.85em;">
Community workshops where participants' faces are 3D scanned and aggregated into "collective masks"
undetectable as human. Includes "Fag Face Mask" (response to sexual orientation detection studies)
and "Black Mask" (on inability to detect dark skin).
</p>
</div>
<div style="background: #f5f5f5; padding: 20px; border-radius: 8px;">
<h4 style="color: #00bcd4; margin-top: 0;">Heather Dewey-Hagborg - Stranger Visions</h4>
<p style="color: #555; font-size: 0.85em;">
Collected hair, cigarette butts, and gum from NYC streets, extracted DNA, and created 3D portraits
of how those individuals might look - a warning about forensic DNA phenotyping.
</p>
</div>
</div>

<!-- ═══════════════════════════════════════════════════════════════════════════ -->
<!-- PROSOPAGNOSIA ASSISTIVE APPS -->
<!-- ═══════════════════════════════════════════════════════════════════════════ -->

<h2 style="font-weight: 300; margin: 40px 0 20px; color: #111; border-bottom: 1px solid #444; padding-bottom: 10px;">Assistive Applications for Prosopagnosia</h2>

<p style="color: #444; margin-bottom: 20px;">
Prosopagnosia (face blindness) affects <strong>2-2.5% of the population</strong> - approximately 8.5 million people in the USA alone.
Those affected can perceive individual facial features but cannot process them holistically, making every person "look the same."
</p>

<div style="background: #e8f5e9; padding: 20px; border-radius: 8px; margin-bottom: 20px; border-left: 3px solid #66bb6a;">
<h4 style="color: #66bb6a; margin-top: 0;">Assistive vs Surveillance: Key Differences</h4>
<div style="display: grid; grid-template-columns: 1fr 1fr; gap: 20px;">
<div>
<p style="color: #555; font-size: 0.9em; margin: 0;"><strong>Assistive Recognition:</strong></p>
<ul style="color: #666; font-size: 0.85em; margin: 5px 0 0; padding-left: 20px;">
<li>Individual control</li>
<li>Limited database (family, friends, colleagues)</li>
<li>Local storage</li>
<li>One-to-one verification</li>
<li>User initiates recognition</li>
</ul>
</div>
<div>
<p style="color: #555; font-size: 0.9em; margin: 0;"><strong>Surveillance:</strong></p>
<ul style="color: #666; font-size: 0.85em; margin: 5px 0 0; padding-left: 20px;">
<li>State/corporate control</li>
<li>Millions of faces</li>
<li>Centralized servers</li>
<li>One-to-many identification</li>
<li>Continuous passive monitoring</li>
</ul>
</div>
</div>
</div>

<h4 style="color: #111; margin-bottom: 15px;">Mobile Apps</h4>
<div style="display: grid; grid-template-columns: 1fr 1fr; gap: 15px; margin-bottom: 20px;">
<div style="background: #f5f5f5; padding: 15px; border-radius: 8px;">
<strong style="color: #4a9eff;">SocialRecall</strong>
<p style="color: #555; font-size: 0.85em; margin: 5px 0 0;">
Developed by Barry Sandrew (Harvard neuroscientist with prosopagnosia). Stores up to 100 faces with names, notes,
and voice memos. All data on local device - no cloud. Android available; iOS in development.
</p>
</div>
<div style="background: #f5f5f5; padding: 15px; border-radius: 8px;">
<strong style="color: #4a9eff;">Microsoft Seeing AI</strong>
<p style="color: #555; font-size: 0.85em; margin: 5px 0 0;">
Free, iOS. Trainable facial recognition with familiar faces. Describes approximate age, expressions, characteristics.
Microsoft maintains this for accessibility while retiring general-use APIs.
</p>
</div>
</div>

<h4 style="color: #111; margin-bottom: 15px;">Wearable Devices</h4>
<div style="display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 15px; margin-bottom: 30px;">
<div style="background: #f5f5f5; padding: 15px; border-radius: 8px;">
<strong style="color: #ffd700;">OrCam MyEye 3 Pro (~$4,500)</strong>
<p style="color: #555; font-size: 0.85em; margin: 5px 0 0;">
Magnetically attaches to any glasses. Learns and announces names of saved contacts. Works completely offline.
Text reading, product and color identification. CES 2022 Innovation Award winner.
</p>
</div>
<div style="background: #f5f5f5; padding: 15px; border-radius: 8px;">
<strong style="color: #ffd700;">Envision Glasses (~$3,500)</strong>
<p style="color: #555; font-size: 0.85em; margin: 5px 0 0;">
Based on Google Glass with ChatGPT integration. Voice commands for identification.
</p>
</div>
<div style="background: #f5f5f5; padding: 15px; border-radius: 8px;">
<strong style="color: #ffd700;">RayBan Meta (~$500)</strong>
<p style="color: #555; font-size: 0.85em; margin: 5px 0 0;">
Consumer-grade smart glasses with AI assistant capabilities.
</p>
</div>
</div>

<!-- ═══════════════════════════════════════════════════════════════════════════ -->
<!-- ETHICAL FRAMEWORK -->
<!-- ═══════════════════════════════════════════════════════════════════════════ -->

<h2 style="font-weight: 300; margin: 40px 0 20px; color: #111; border-bottom: 1px solid #444; padding-bottom: 10px;">Ethical Framework for Assistive Design</h2>

<div style="background: #f5f5f5; padding: 20px; border-radius: 8px; margin-bottom: 30px;">
<h4 style="color: #66bb6a; margin-bottom: 15px;">Recommended Principles</h4>
<ul style="color: #555; font-size: 0.9em; margin: 0; padding-left: 20px;">
<li>Informed and affirmative user consent</li>
<li>Notification to third parties when enrolled in database</li>
<li>Exclusively local storage when possible</li>
<li>Data retention limits and automatic deletion</li>
<li>Minimal databases (no persistent tracking)</li>
<li>Regular demographic bias audits</li>
<li>Clear documentation of system limitations</li>
</ul>
</div>

<!-- ═══════════════════════════════════════════════════════════════════════════ -->
<!-- ESSENTIAL READINGS -->
<!-- ═══════════════════════════════════════════════════════════════════════════ -->

<h2 style="font-weight: 300; margin: 40px 0 20px; color: #111; border-bottom: 1px solid #444; padding-bottom: 10px;">Essential Readings</h2>

<ul style="color: #4a9eff; font-size: 0.9em; margin: 0; padding-left: 20px;">
<li><strong>Gender Shades:</strong> gendershades.org/overview.html</li>
<li><strong>NIST FRVT Demographics:</strong> nvlpubs.nist.gov/nistpubs/ir/2019/NIST.IR.8280.pdf</li>
<li><strong>EU AI Act Article 5:</strong> artificialintelligenceact.eu/article/5/</li>
<li><strong>ACLU Williams Case:</strong> aclu.org/cases/williams-v-city-of-detroit-face-recognition-false-arrest</li>
<li><strong>Algorithmic Justice League:</strong> ajl.org</li>
</ul>

<p style="color: #666; font-size: 0.8em; margin-top: 40px; text-align: center;">
Note: WIDER FACE accuracy shown as Easy/Medium/Hard percentages. LFW = Labeled Faces in the Wild verification benchmark.
Speed values are approximate and vary by hardware. Documented biases from NIST FRVT reports and Gender Shades study.
</p>

</div>
""")

    gr.HTML(f"""
        <div style="text-align: center; padding: 40px 0 20px; color: #666; font-size: 0.8em;">
            Artefacto v{VERSION} - Yet The Faces Research Project
        </div>
    """)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    print(f"""
+---------------------------------------------------------+
|                                                         |
|                 ARTEFACTO - Yet The Faces               |
|                       v{VERSION}                           |
|                                                         |
|  http://localhost:{args.port}                                |
|                                                         |
+---------------------------------------------------------+
""")

    app.launch(server_name="0.0.0.0", server_port=args.port, share=args.share, show_error=True)
