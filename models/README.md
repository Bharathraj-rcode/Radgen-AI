# Model Weights — RadGen AI

## Primary Model: CheXNet (DenseNet-121)
- Paper: Rajpurkar et al. 2017 — "CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays"
- Architecture: DenseNet-121 fine-tuned on NIH ChestX-ray14 dataset
- Classes: 14 thoracic pathologies
- Input: 224x224 grayscale chest X-ray
- Performance: AUC 0.841 (original paper)

## Download Weights
- Official: https://github.com/zoogzog/chexnet
- HuggingFace: https://huggingface.co/pytorch/CheXNet

## Usage in RadGen AI
The classifier.py module uses mock classification for demo.
To enable real inference:
1. Download `model.pth.tar` 
2. Place in this `/models/` folder
3. Uncomment the torch inference block in `backend/classifier.py`

## LLM: Claude (Anthropic)
- Model: claude-opus-4-5 (vision + language)
- Used for: ACR report generation from image + classification
- API key: set ANTHROPIC_API_KEY environment variable

## Explainability: Grad-CAM
- Method: Gradient-weighted Class Activation Mapping (Selvaraju et al. 2017)
- Purpose: Highlights image regions contributing to AI decision
- Output: Heatmap overlay on original X-ray
- Implementation: backend/preprocess.py → apply_gradcam_overlay()
