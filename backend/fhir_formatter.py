"""
RadGen AI - FHIR R4 Report Formatter
Converts structured radiology report to HL7 FHIR R4 DiagnosticReport resource.
Enables EHR integration (Epic, Cerner, OpenEHR).
"""
from datetime import datetime
import uuid


def to_fhir_report(report: dict, patient_info: dict) -> dict:
    """
    Convert RadGen report to FHIR R4 DiagnosticReport resource.
    Standard: https://www.hl7.org/fhir/diagnosticreport.html
    """
    report_id = report.get("report_id", str(uuid.uuid4()))
    timestamp = report.get("timestamp", datetime.utcnow().isoformat() + "Z")

    # Build FHIR observations for each finding
    observations = []
    for i, icd in enumerate(report.get("icd10_codes", [])):
        obs_id = str(uuid.uuid4())
        observations.append({
            "reference": f"Observation/{obs_id}",
            "display": icd
        })

    # Build presented form (human-readable)
    presented_text = _build_narrative(report)

    fhir = {
        "resourceType": "DiagnosticReport",
        "id": report_id,
        "meta": {
            "versionId": "1",
            "lastUpdated": timestamp,
            "profile": ["http://hl7.org/fhir/StructureDefinition/DiagnosticReport"]
        },
        "status": "preliminary" if report.get("requires_radiologist_review") else "final",
        "category": [
            {
                "coding": [{
                    "system": "http://terminology.hl7.org/CodeSystem/v2-0074",
                    "code": "RAD",
                    "display": "Radiology"
                }]
            }
        ],
        "code": {
            "coding": [{
                "system": "http://loinc.org",
                "code": "24627-2",
                "display": "Chest X-ray AP"
            }],
            "text": f"{report.get('modality', 'CXR')} {report.get('body_region', 'Chest')}"
        },
        "subject": {
            "reference": "Patient/anonymous",
            "display": f"Age {patient_info.get('age')}, {patient_info.get('sex')}"
        },
        "effectiveDateTime": timestamp,
        "issued": timestamp,
        "performer": [{
            "reference": "Practitioner/ai-radgen",
            "display": "RadGen AI v1.0 (AI-assisted, pending radiologist review)"
        }],
        "result": observations,
        "conclusion": report.get("impression", ""),
        "conclusionCode": [
            {
                "coding": [{
                    "system": "http://hl7.org/fhir/sid/icd-10-cm",
                    "code": code.split(" ")[0] if isinstance(code, str) else "",
                    "display": code if isinstance(code, str) else str(code)
                }]
            }
            for code in report.get("icd10_codes", [])
        ],
        "presentedForm": [{
            "contentType": "text/plain",
            "language": "en-US",
            "title": "ACR Structured Radiology Report",
            "data": presented_text
        }],
        "extension": [
            {
                "url": "http://radgen.ai/fhir/extension/confidence-score",
                "valueDecimal": report.get("confidence_score", 0.0)
            },
            {
                "url": "http://radgen.ai/fhir/extension/severity",
                "valueString": report.get("severity", "UNKNOWN")
            },
            {
                "url": "http://radgen.ai/fhir/extension/requires-radiologist-review",
                "valueBoolean": report.get("requires_radiologist_review", True)
            }
        ]
    }

    return fhir


def _build_narrative(report: dict) -> str:
    """Build plain text narrative for FHIR presentedForm"""
    lines = [
        "=" * 60,
        "RADGEN AI - RADIOLOGY REPORT",
        "=" * 60,
        f"Report ID: {report.get('report_id', 'N/A')}",
        f"Date: {report.get('timestamp', 'N/A')}",
        f"Modality: {report.get('modality', 'N/A')}",
        f"Severity: {report.get('severity', 'N/A')}",
        "",
        "INDICATION:",
        report.get("indication", "Not provided"),
        "",
        "TECHNIQUE:",
        report.get("technique", "Not provided"),
        "",
        "FINDINGS:",
    ]

    findings = report.get("findings", {})
    if isinstance(findings, dict):
        for region, text in findings.items():
            if text and text.strip():
                lines.append(f"  {region.replace('_', ' ').title()}: {text}")
    else:
        lines.append(str(findings))

    lines += [
        "",
        "IMPRESSION:",
        report.get("impression", "Not provided"),
        "",
        "RECOMMENDATION:",
        report.get("recommendation", "Not provided"),
        "",
        "ICD-10 CODES:",
        ", ".join(report.get("icd10_codes", [])),
        "",
        "-" * 60,
        "*** AI-GENERATED REPORT - REQUIRES RADIOLOGIST VERIFICATION ***",
        "-" * 60,
    ]

    import base64
    return base64.b64encode("\n".join(lines).encode()).decode()
