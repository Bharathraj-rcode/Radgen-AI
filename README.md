# 🫁 RadGen AI — Chest X-Ray Report Generator

An AI-powered radiology report generation system that analyzes chest X-ray images using DenseNet121 and generates structured diagnostic reports via Claude API.

## 🔍 Features
- Chest X-ray classification using DenseNet121 (trained on ChestX-ray14 dataset)
- AI-generated diagnostic reports using Claude API
- Offline template-based report fallback
- FHIR-formatted structured output
- Flask backend with HTML/CSS/JS frontend

## 🛠️ Tech Stack
| Layer | Technology |
|---|---|
| Deep Learning Model | DenseNet121 |
| AI Report Generation | Claude API (Anthropic) |
| Backend | Python, Flask |
| Frontend | HTML, CSS, JavaScript |
| Output Standard | FHIR, JSON |

## 🚀 How It Works
1. Upload a chest X-ray image
2. DenseNet121 classifies pathologies
3. Claude API generates a structured radiology report
4. Report is formatted as FHIR-compliant JSON output

## 📁 Project Structure
RadGen-AI/
├── backend/
│   ├── app.py
│   ├── classifier.py
│   ├── report_generator.py
│   ├── fhir_formatter.py
│   ├── preprocess.py
│   └── safety_guard.py
├── frontend/
│   ├── index.html
│   ├── app.js
│   └── style.css
├── models/
│   └── chexnet.pth
├── data/
└── requirements.txt

## ⚙️ Setup
```bash
pip install -r requirements.txt
python backend/app.py
```

## 👨‍💻 Author
Bharath — Biomedical Engineering, Excel Engineering College  
[GitHub](https://github.com/Bharathraj-rcode)
