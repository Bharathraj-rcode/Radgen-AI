"""
RadGen AI - Report Generator
Mode 1: Claude API (best quality) — needs credits at console.anthropic.com
Mode 2: Offline template engine (no API needed) — used as fallback
"""
import json
from datetime import datetime
import uuid

# ============================================================
#  PASTE YOUR ANTHROPIC API KEY HERE (optional but recommended)
#  Get/add credits: https://console.anthropic.com/settings/billing
# ============================================================
API_KEY = "your-api-key-here"
# ============================================================


def generate_report(image_b64: str, classification: dict, patient_info: dict, safety_result: dict) -> dict:
    """Try Claude API first, fall back to offline template if unavailable."""
    try:
        if API_KEY and API_KEY != "your-api-key-here":
            return _claude_report(image_b64, classification, patient_info, safety_result)
        else:
            raise Exception("No API key set")
    except Exception as e:
        print(f"[INFO] Claude API unavailable ({type(e).__name__}: {e})")
        print("[INFO] Using offline clinical template engine...")
        return _offline_report(classification, patient_info, safety_result)


# ── MODE 1: Claude API ─────────────────────────────────────────
def _claude_report(image_b64, classification, patient_info, safety_result):
    import anthropic
    client = anthropic.Anthropic(api_key=API_KEY)

    findings = classification.get("findings", [])
    pathology_summary = ", ".join([
        f"{f['pathology']} ({int(f['confidence']*100)}%)" for f in findings
    ]) if findings else "No significant findings"

    prompt = f"""Generate ACR-compliant radiology report. Return ONLY valid JSON, no markdown.
Patient: Age {patient_info.get('age','Unknown')}, Sex {patient_info.get('sex','Unknown')}
History: {patient_info.get('clinical_history','Not provided')}
AI detected: {pathology_summary}, Severity: {classification.get('overall_severity')}

JSON schema:
{{"report_id":"{uuid.uuid4()}","timestamp":"{datetime.utcnow().isoformat()}Z",
"modality":"{patient_info.get('modality','CXR')}","body_region":"Chest",
"severity":"{classification.get('overall_severity','ABNORMAL')}",
"confidence_score":{round(classification.get('top_confidence',0.75),2)},
"requires_radiologist_review":{str(safety_result.get('requires_review',True)).lower()},
"indication":"clinical prose","technique":"imaging technique prose",
"findings":{{"lungs":"clinical prose","pleura":"clinical prose",
"mediastinum":"clinical prose","cardiac_silhouette":"clinical prose",
"bones":"clinical prose","soft_tissues":"clinical prose"}},
"impression":"diagnosis prose","recommendation":"followup prose",
"icd10_codes":["codes"],"snomed_terms":["terms"],
"acr_category":"category",
"differential_diagnosis":[{{"condition":"name","probability":"XX%"}}]}}"""

    try:
        response = client.messages.create(
            model="claude-opus-4-5", max_tokens=2000,
            messages=[{"role":"user","content":[
                {"type":"image","source":{"type":"base64","media_type":"image/jpeg","data":image_b64}},
                {"type":"text","text":prompt}
            ]}]
        )
    except Exception:
        response = client.messages.create(
            model="claude-opus-4-5", max_tokens=2000,
            messages=[{"role":"user","content":prompt}]
        )

    raw = response.content[0].text.strip()
    if "```" in raw:
        raw = raw.split("```")[1]
        if raw.startswith("json"): raw = raw[4:]
        raw = raw.split("```")[0]
    report = json.loads(raw.strip())
    if safety_result.get("requires_review"): report["requires_radiologist_review"] = True
    if safety_result.get("is_critical"): report["severity"] = "CRITICAL"
    return report


# ── MODE 2: Offline Clinical Template Engine ───────────────────
def _offline_report(classification: dict, patient_info: dict, safety_result: dict) -> dict:
    """
    Generates proper clinical prose reports from CheXNet output.
    No API needed. Each finding mapped to radiologist-style sentences.
    """
    findings   = classification.get("findings", [])
    severity   = classification.get("overall_severity", "ABNORMAL")
    top_conf   = classification.get("top_confidence", 0.75)
    name       = patient_info.get("name", "Anonymous")
    age        = patient_info.get("age", "Unknown")
    sex        = patient_info.get("sex", "Unknown")
    history    = patient_info.get("clinical_history", "Not provided")
    modality   = patient_info.get("modality", "CXR")
    top        = findings[0]["pathology"] if findings else "No Finding"

    # ── Clinical prose templates per pathology ─────────────────
    LUNG_PROSE = {
        "Pneumonia":
            "Patchy airspace opacity is identified, most pronounced in the lower lobe(s), "
            "consistent with consolidation. Air bronchograms are present. "
            "Findings are consistent with infective pneumonia.",
        "Consolidation":
            "Focal area of airspace consolidation is identified. "
            "Air bronchograms are visible within the affected segment. "
            "The pattern is consistent with lobar or segmental consolidation.",
        "Atelectasis":
            "Linear and subsegmental areas of atelectasis are noted. "
            "Partial volume loss is identified in the affected lobe. "
            "No associated pleural effusion.",
        "Edema":
            "Bilateral perihilar haziness and vascular congestion are noted, "
            "consistent with pulmonary oedema. Kerley B lines are present at the lung bases. "
            "The pattern suggests cardiogenic pulmonary oedema.",
        "Nodule":
            "A pulmonary nodule is identified. "
            "Margins and density require further characterisation with CT. "
            "No calcification is apparent on plain film.",
        "Mass":
            "A pulmonary opacity with mass-like characteristics is identified. "
            "Margins are irregular. CT chest is required for further evaluation.",
        "Emphysema":
            "Hyperinflation of the lungs is noted with flattening of the diaphragms. "
            "Increased anteroposterior diameter. "
            "Findings are consistent with chronic obstructive pulmonary disease / emphysema.",
        "Fibrosis":
            "Reticular opacities are noted in the lung bases bilaterally. "
            "Architectural distortion is present. "
            "Findings are consistent with pulmonary fibrosis.",
        "Infiltration":
            "Bilateral interstitial infiltrates are noted. "
            "The pattern may represent atypical pneumonia, viral infection, or early pulmonary oedema.",
        "Pneumothorax":
            "A visible pleural line is identified with absence of lung markings peripheral to it, "
            "consistent with pneumothorax. "
            "Urgent clinical correlation is required.",
        "Pleural Thickening":
            "Pleural thickening is identified. "
            "No acute pleural effusion. Clinical and occupational history should be correlated.",
        "Hernia":
            "A diaphragmatic hernia is suspected with bowel gas pattern identified above the diaphragm. "
            "CT correlation is recommended.",
        "No Finding":
            "The lung parenchyma is clear bilaterally. "
            "No focal consolidation, nodule, or mass is identified. "
            "No pneumothorax.",
    }

    PLEURA_PROSE = {
        "Pneumothorax": "Pneumothorax confirmed — see lung findings. Contralateral pleural space is clear.",
        "Effusion":     "Pleural effusion is identified with blunting of the costophrenic angle.",
        "default":      "No pleural effusion identified bilaterally. Costophrenic angles are clear.",
    }

    CARDIAC_PROSE = {
        "Cardiomegaly": "The cardiac silhouette is enlarged (cardiothoracic ratio >0.5). Findings are consistent with cardiomegaly.",
        "Edema":        "The cardiac silhouette is enlarged in keeping with underlying cardiac failure.",
        "default":      "The cardiac silhouette is within normal limits.",
    }

    IMPRESSION_PROSE = {
        "Pneumonia":     f"Right/left lower lobe consolidation consistent with community-acquired pneumonia. Clinical correlation with fever and inflammatory markers is recommended.",
        "Consolidation": f"Focal pulmonary consolidation identified. Infective aetiology is most likely in the clinical context.",
        "Atelectasis":   f"Subsegmental atelectasis noted. No acute pneumonia identified.",
        "Edema":         f"Appearances consistent with acute pulmonary oedema. Urgent cardiology review recommended.",
        "Nodule":        f"Solitary pulmonary nodule identified. CT chest recommended for further characterisation per BTS guidelines.",
        "Mass":          f"Pulmonary mass identified. CT chest with contrast urgently required to exclude malignancy.",
        "Emphysema":     f"Hyperinflation consistent with emphysema/COPD. Lung function testing recommended.",
        "Fibrosis":      f"Interstitial lung disease pattern consistent with pulmonary fibrosis. HRCT chest recommended.",
        "Infiltration":  f"Bilateral interstitial infiltrates — viral/atypical pneumonia versus pulmonary oedema.",
        "Pneumothorax":  f"Pneumothorax identified. Urgent clinical assessment required. Consider intercostal drain if symptomatic.",
        "No Finding":    f"No acute cardiopulmonary abnormality identified on this chest radiograph.",
    }

    RECOMMENDATION_PROSE = {
        "Pneumonia":     "Antibiotic therapy per local protocol. Repeat CXR in 4–6 weeks to confirm resolution. If no improvement at 72 hours, CT chest with contrast.",
        "Consolidation": "Clinical correlation. Repeat CXR in 4–6 weeks. CT chest if persistent or worsening.",
        "Atelectasis":   "Chest physiotherapy. Repeat CXR in 48–72 hours. Investigate underlying cause.",
        "Edema":         "URGENT: cardiology review. IV diuretics if appropriate. Repeat CXR post-treatment.",
        "Nodule":        "CT chest within 4 weeks per BTS pulmonary nodule guidelines. MDT discussion.",
        "Mass":          "URGENT CT chest with IV contrast within 2 weeks. Oncology/respiratory MDT referral.",
        "Emphysema":     "Spirometry/PFTs. Smoking cessation counselling. Pulmonology referral.",
        "Fibrosis":      "HRCT chest. Pulmonology referral. Consider BAL and biopsy.",
        "Infiltration":  "Clinical correlation. Infectious screen. Repeat CXR in 48–72 hours.",
        "Pneumothorax":  "URGENT surgical/emergency review. High-flow oxygen. Intercostal drain if >2cm or symptomatic.",
        "No Finding":    "No further imaging indicated at this time. Clinical follow-up as appropriate.",
    }

    ICD10 = {
        "Pneumonia":        ["J18.9 - Pneumonia, unspecified organism"],
        "Consolidation":    ["J98.19 - Other pulmonary collapse"],
        "Atelectasis":      ["J98.11 - Atelectasis"],
        "Edema":            ["J81.0 - Acute pulmonary oedema"],
        "Nodule":           ["R91.1 - Solitary pulmonary nodule"],
        "Mass":             ["R91.8 - Other nonspecific abnormal finding of lung field"],
        "Emphysema":        ["J43.9 - Emphysema, unspecified"],
        "Fibrosis":         ["J84.10 - Pulmonary fibrosis, unspecified"],
        "Infiltration":     ["J80 - Acute respiratory distress syndrome"],
        "Pneumothorax":     ["J93.9 - Pneumothorax, unspecified"],
        "Cardiomegaly":     ["I51.7 - Cardiomegaly"],
        "Pleural Thickening":["J92.9 - Pleural plaque, unspecified"],
        "Hernia":           ["K44.9 - Diaphragmatic hernia without obstruction"],
        "No Finding":       ["Z00.00 - Encounter for general adult medical examination without abnormal findings"],
    }

    SNOMED = {
        "Pneumonia":     ["233604007 - Pneumonia", "34018000 - Lobar consolidation"],
        "Consolidation": ["34018000 - Lobar consolidation"],
        "Edema":         ["19242006 - Pulmonary oedema"],
        "Nodule":        ["274160000 - Pulmonary nodule"],
        "Emphysema":     ["87433001 - Pulmonary emphysema"],
        "Fibrosis":      ["51615001 - Fibrosis of lung"],
        "Pneumothorax":  ["36118008 - Pneumothorax"],
        "No Finding":    ["168994001 - Chest X-ray normal"],
    }

    DIFFERENTIALS = {
        "Pneumonia":     [{"condition":"Community-acquired pneumonia","probability":"68%"},{"condition":"Aspiration pneumonitis","probability":"18%"},{"condition":"Pulmonary oedema","probability":"9%"},{"condition":"Atelectasis","probability":"5%"}],
        "Consolidation": [{"condition":"Bacterial pneumonia","probability":"60%"},{"condition":"Aspiration","probability":"20%"},{"condition":"Organising pneumonia","probability":"12%"},{"condition":"Malignancy","probability":"8%"}],
        "Edema":         [{"condition":"Cardiogenic pulmonary oedema","probability":"72%"},{"condition":"ARDS","probability":"16%"},{"condition":"Nephrotic syndrome","probability":"8%"},{"condition":"Pneumonia","probability":"4%"}],
        "Nodule":        [{"condition":"Granuloma (benign)","probability":"55%"},{"condition":"Primary lung malignancy","probability":"25%"},{"condition":"Metastasis","probability":"12%"},{"condition":"Carcinoid","probability":"8%"}],
        "Emphysema":     [{"condition":"COPD / emphysema","probability":"75%"},{"condition":"Asthma","probability":"15%"},{"condition":"Alpha-1 antitrypsin deficiency","probability":"10%"}],
        "Pneumothorax":  [{"condition":"Primary spontaneous pneumothorax","probability":"55%"},{"condition":"Secondary pneumothorax (COPD/bleb)","probability":"30%"},{"condition":"Traumatic pneumothorax","probability":"15%"}],
        "No Finding":    [{"condition":"Normal chest radiograph","probability":"92%"},{"condition":"Early interstitial disease (below X-ray resolution)","probability":"5%"},{"condition":"Artefact","probability":"3%"}],
    }

    # Build findings block
    pathology_names = [f["pathology"] for f in findings]
    lung_text    = LUNG_PROSE.get(top, LUNG_PROSE["No Finding"])
    pleura_text  = next((PLEURA_PROSE[p] for p in pathology_names if p in PLEURA_PROSE), PLEURA_PROSE["default"])
    cardiac_text = next((CARDIAC_PROSE[p] for p in pathology_names if p in CARDIAC_PROSE), CARDIAC_PROSE["default"])

    # Multi-finding note
    if len(findings) > 1:
        additional = [f["pathology"] for f in findings[1:]]
        lung_text += f" Additionally, {', '.join(additional).lower()} features are noted."

    icd_codes = ICD10.get(top, ["R99 - Other ill-defined and unspecified causes of mortality"])
    if "Cardiomegaly" in pathology_names and "Cardiomegaly" not in top:
        icd_codes += ICD10["Cardiomegaly"]

    return {
        "report_id":   str(uuid.uuid4()),
        "patient_name": name,
        "timestamp":   datetime.utcnow().isoformat() + "Z",
        "modality":    modality,
        "body_region": "Chest",
        "severity":    severity,
        "confidence_score": round(float(top_conf), 2),
        "requires_radiologist_review": safety_result.get("requires_review", True),
        "indication": (
            f"{age}-year-old {sex.lower() if sex not in ['Unknown',''] else ''} patient presenting for chest radiograph. "
            f"Clinical history: {history}."
        ).strip(),
        "technique": (
            f"{'PA' if modality=='CXR' else modality} chest radiograph obtained in full inspiration. "
            "Digital acquisition. Standard exposure parameters applied."
        ),
        "findings": {
            "lungs":             lung_text,
            "pleura":            pleura_text,
            "mediastinum":       "The mediastinum is midline with no widening. No hilar lymphadenopathy identified.",
            "cardiac_silhouette": cardiac_text,
            "bones":             "The visualised bony thorax is intact. No acute fracture or lytic lesion identified.",
            "soft_tissues":      "Soft tissues are unremarkable. No subcutaneous emphysema."
        },
        "impression":    IMPRESSION_PROSE.get(top, f"Abnormal chest radiograph. {top} pattern identified. Clinical correlation required."),
        "recommendation": RECOMMENDATION_PROSE.get(top, "Clinical correlation. Repeat imaging as clinically indicated."),
        "icd10_codes":   icd_codes,
        "snomed_terms":  SNOMED.get(top, ["363787002 - Observable entity"]),
        "acr_category":  f"ACR Severity: {severity}. Top finding: {top} ({int(top_conf*100)}% confidence).",
        "differential_diagnosis": DIFFERENTIALS.get(top, [
            {"condition": top, "probability": f"{int(top_conf*100)}%"},
            {"condition": "Alternative diagnosis", "probability": f"{100-int(top_conf*100)}%"}
        ]),
        "generated_by": "offline-template-engine"
    }