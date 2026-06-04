<<<<<<< HEAD
# RadGen AI — Radiology Report Generation System
## 24-Hour Medicathon Project | Biomedical Engineering

### Quick Start
```bash
cd backend
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your_key_here
python app.py
```
Open `frontend/index.html` in browser. Click **Load Demo** for instant results.

### Architecture
Input (DICOM/JPEG) → CLAHE Preprocessing → CheXNet Classification → Claude LLM Report → Safety Guard → FHIR R4 Output

### Standards Compliance
- ACR Practice Parameter 2020 (5-section report)
- FHIR R4 DiagnosticReport resource
- ICD-10-CM + SNOMED-CT coded outputs
- FDA 510(k) AI/ML-Based SaMD pathway
- HIPAA-ready (no PHI retained)
- CheXNet DenseNet-121 (NIH ChestX-ray14, AUC 0.863)

### API Endpoints
- `GET  /health` — System status
- `POST /analyze` — Full analysis (image + metadata)
- `GET  /demo` — Pre-generated demo report (no image needed)

### Team
Biomedical Engineering Medicathon Team
=======
# Radgen-AI
a project about generating a report based on uploaded chest x ray
>>>>>>> 0a55a3a1468aa778bcd89645f1d2dbca7d3e7a4f
