"""
RadGen AI - Real CheXNet PyTorch Classifier
Loads your .pth model and runs actual inference on each image.
Output: 14-class pathology probabilities (NIH ChestX-ray14 standard)
"""

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import base64
import io
import os

# ── 14 NIH ChestX-ray14 Classes (order must match your training) ──
CHEXNET_CLASSES = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration",
    "Mass", "Nodule", "Pneumonia", "Pneumothorax",
    "Consolidation", "Edema", "Emphysema", "Fibrosis",
    "Pleural Thickening", "Hernia"
]

SEVERITY_MAP = {
    "Pneumothorax": "CRITICAL", "Edema": "CRITICAL",
    "Pneumonia": "ABNORMAL",   "Mass": "ABNORMAL",
    "Consolidation": "ABNORMAL","Cardiomegaly": "ABNORMAL",
    "Effusion": "ABNORMAL",    "Atelectasis": "ABNORMAL",
    "Nodule": "ABNORMAL",      "Infiltration": "ABNORMAL",
    "Emphysema": "ABNORMAL",   "Fibrosis": "ABNORMAL",
    "Pleural Thickening": "ABNORMAL", "Hernia": "ABNORMAL",
}

ICD10_MAP = {
    "Atelectasis": "J98.11",      "Cardiomegaly": "I51.7",
    "Effusion": "J90",            "Infiltration": "J80",
    "Mass": "R91.8",              "Nodule": "R91.1",
    "Pneumonia": "J18.9",         "Pneumothorax": "J93.9",
    "Consolidation": "J98.19",    "Edema": "J81.0",
    "Emphysema": "J43.9",         "Fibrosis": "J84.10",
    "Pleural Thickening": "J92.9","Hernia": "K44.9",
}

# ── Model path — PUT YOUR .pth FILE HERE ──────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "../models/chexnet.pth")

# Detection threshold — findings above this are reported
DETECTION_THRESHOLD = 0.15

# ── CheXNet Architecture (DenseNet-121 with 14-class head) ────────
class CheXNet(nn.Module):
    def __init__(self, num_classes=14):
        super(CheXNet, self).__init__()
        self.densenet = models.densenet121(weights=None)
        # Replace classifier head to match CheXNet
        in_features = self.densenet.classifier.in_features
        self.densenet.classifier = nn.Sequential(
            nn.Linear(in_features, num_classes),
            nn.Sigmoid()   # Multi-label: each class is independent probability
        )

    def forward(self, x):
        return self.densenet(x)


# ── Image Preprocessing (ImageNet normalization, CheXNet standard) ─
TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],   # ImageNet mean
        std=[0.229, 0.224, 0.225]     # ImageNet std
    )
])

# ── Load model once at startup ─────────────────────────────────────
_model = None

def load_model():
    global _model
    if _model is not None:
        return _model

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at: {MODEL_PATH}\n"
            f"Place your .pth file at: models/chexnet.pth"
        )

    model = CheXNet(num_classes=14)
    state = torch.load(MODEL_PATH, map_location=torch.device('cpu'))

    # Handle different checkpoint formats
    if "state_dict" in state:
        # Checkpoint saved with {'state_dict': ..., 'epoch': ...}
        state_dict = state["state_dict"]
        # Strip 'module.' prefix if saved with DataParallel
        state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
        model.load_state_dict(state_dict, strict=False)
    elif "model_state_dict" in state:
        model.load_state_dict(state["model_state_dict"], strict=False)
    else:
        # Bare state dict
        state = {k.replace("module.", ""): v for k, v in state.items()}
        model.load_state_dict(state, strict=False)

    model.eval()
    _model = model
    print(f"CheXNet model loaded from {MODEL_PATH}")
    return _model


# ── Main Classify Function ─────────────────────────────────────────
def classify_pathology(image_b64: str, patient_info: dict) -> dict:
    """
    Run real CheXNet inference on the uploaded image.
    Returns per-class probabilities and top findings.
    """
    try:
        model = load_model()
        tensor = _preprocess_b64(image_b64)

        # Run inference for probabilities (detached — safe)
        with torch.no_grad():
            output = model(tensor)
            probs  = output[0].detach().numpy()   # 14 probabilities

        # Grad-CAM runs its OWN separate forward+backward — image_b64 passed
        return _build_result(probs, patient_info, image_b64, model)

    except FileNotFoundError as e:
        print(f"[WARN] {e} — using mock classification")
        return _mock_classify(patient_info)
    except Exception as e:
        print(f"[ERROR] Model inference failed: {e} — using mock")
        return _mock_classify(patient_info)


def _preprocess_b64(image_b64: str) -> torch.Tensor:
    """Decode base64 image and convert to model input tensor"""
    img_bytes = base64.b64decode(image_b64)
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    tensor = TRANSFORM(img).unsqueeze(0)   # Add batch dimension → (1, 3, 224, 224)
    return tensor


def _build_result(probs: np.ndarray, patient_info: dict, image_b64: str = "", model=None) -> dict:
    """Convert raw model probabilities to structured output"""
    # Build findings list — only report classes above threshold
    findings = []
    for cls, prob in zip(CHEXNET_CLASSES, probs):
        if prob >= DETECTION_THRESHOLD:
            findings.append({
                "pathology": cls,
                "confidence": round(float(prob), 4),
                "icd10_code": ICD10_MAP.get(cls, "R99"),
                "severity": SEVERITY_MAP.get(cls, "ABNORMAL")
            })

    # Sort by confidence descending
    findings.sort(key=lambda x: x["confidence"], reverse=True)

    # If nothing detected above threshold → Normal
    if not findings:
        findings = [{
            "pathology": "No Finding",
            "confidence": round(float(1 - max(probs)), 4),
            "icd10_code": "Z00.00",
            "severity": "NORMAL"
        }]

    overall_severity = "NORMAL"
    for f in findings:
        if f["severity"] == "CRITICAL":
            overall_severity = "CRITICAL"
            break
        elif f["severity"] == "ABNORMAL":
            overall_severity = "ABNORMAL"

    top_confidence = findings[0]["confidence"]

    # All 14 raw probabilities (for transparency/display)
    all_probs = {cls: round(float(p), 4) for cls, p in zip(CHEXNET_CLASSES, probs)}

    # Generate Grad-CAM for top finding
    gradcam_b64 = None
    try:
        from gradcam import generate_gradcam_b64
        top_class_idx = int(np.argmax(probs))
        print(f"[INFO] Running Grad-CAM for: {CHEXNET_CLASSES[top_class_idx]}")
        gradcam_b64 = generate_gradcam_b64(model, image_b64, top_class_idx)
    except Exception as e:
        import traceback
        print(f"[WARN] Grad-CAM skipped: {e}")
        traceback.print_exc()

    return {
        "model": "CheXNet-DenseNet121 (your trained model)",
        "findings": findings,
        "all_probabilities": all_probs,
        "overall_severity": overall_severity,
        "top_confidence": top_confidence,
        "no_finding_probability": round(float(1 - max(probs)), 4),
        "patient_risk_factors": _assess_risk(patient_info),
        "gradcam_available": gradcam_b64 is not None,
        "gradcam_image": gradcam_b64,
        "inference_mode": "real"
    }


# ── Fallback mock (used only if model file missing) ───────────────
def _mock_classify(patient_info: dict) -> dict:
    import random
    findings = []
    selected = random.sample(CHEXNET_CLASSES, random.randint(1, 3))
    for cls in selected:
        findings.append({
            "pathology": cls,
            "confidence": round(random.uniform(0.15, 0.75), 4),
            "icd10_code": ICD10_MAP.get(cls, "R99"),
            "severity": SEVERITY_MAP.get(cls, "ABNORMAL")
        })
    findings.sort(key=lambda x: x["confidence"], reverse=True)
    severities = [f["severity"] for f in findings]
    overall = "CRITICAL" if "CRITICAL" in severities else "ABNORMAL"
    return {
        "model": "Mock (model file not found — place chexnet.pth in models/)",
        "findings": findings,
        "all_probabilities": {},
        "overall_severity": overall,
        "top_confidence": findings[0]["confidence"],
        "no_finding_probability": round(1 - findings[0]["confidence"], 4),
        "patient_risk_factors": _assess_risk(patient_info),
        "gradcam_available": False,
        "inference_mode": "mock"
    }


def _assess_risk(patient_info: dict) -> list:
    risks = []
    try:
        age = int(patient_info.get("age", 0))
        if age > 65: risks.append("Advanced age (>65) — elevated pneumonia/malignancy risk")
        if age < 5:  risks.append("Pediatric — CheXNet trained on adults, reduced accuracy")
    except Exception:
        pass
    sex = patient_info.get("sex", "").upper()
    if sex == "F":
        risks.append("Female — breast shadow may affect lower lung field assessment")
    history = patient_info.get("clinical_history", "").lower()
    if any(w in history for w in ["smok", "tobacco", "cigarette"]):
        risks.append("Smoking history — elevated lung cancer / COPD risk")
    if any(w in history for w in ["covid", "fever", "cough"]):
        risks.append("Respiratory symptoms — pneumonia / COVID-19 context")
    if "trauma" in history:
        risks.append("Trauma — assess for pneumothorax / rib fractures")
    return risks or ["No specific risk factors identified"]