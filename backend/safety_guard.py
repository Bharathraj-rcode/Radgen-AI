"""
RadGen AI - Safety & Hallucination Guard
Biomedical AI safety layer:
- Confidence threshold enforcement
- Critical finding escalation
- Hallucination risk scoring
- Human-in-the-loop flagging
"""

CONFIDENCE_THRESHOLD = 0.85     # Below this: flag for radiologist review
CRITICAL_THRESHOLD = 0.70       # Critical conditions flagged even at lower confidence
CRITICAL_CONDITIONS = [
    "Pneumothorax", "Tension Pneumothorax", "Aortic Dissection",
    "Pulmonary Embolism", "Cardiac Tamponade", "Edema"
]


def safety_check(classification: dict) -> dict:
    """
    Run safety checks on AI classification before report generation.
    Returns safety flags and recommendations.
    """
    findings = classification.get("findings", [])
    top_confidence = classification.get("top_confidence", 1.0)
    overall_severity = classification.get("overall_severity", "NORMAL")

    flags = []
    is_critical = False
    requires_review = False

    # Check 1: Confidence threshold
    if top_confidence < CONFIDENCE_THRESHOLD:
        requires_review = True
        flags.append({
            "type": "LOW_CONFIDENCE",
            "message": f"Top pathology confidence {top_confidence:.1%} below threshold {CONFIDENCE_THRESHOLD:.0%}",
            "action": "Radiologist review mandatory before clinical use"
        })

    # Check 2: Critical pathology detection
    for finding in findings:
        pathology = finding.get("pathology", "")
        confidence = finding.get("confidence", 0)
        if pathology in CRITICAL_CONDITIONS and confidence >= CRITICAL_THRESHOLD:
            is_critical = True
            requires_review = True
            flags.append({
                "type": "CRITICAL_FINDING",
                "message": f"CRITICAL: {pathology} detected (confidence: {confidence:.1%})",
                "action": "IMMEDIATE radiologist/emergency physician notification required",
                "urgency": "STAT"
            })

    # Check 3: Multiple conflicting high-confidence findings
    high_conf = [f for f in findings if f.get("confidence", 0) > 0.8]
    if len(high_conf) > 2:
        flags.append({
            "type": "MULTIPLE_FINDINGS",
            "message": f"{len(high_conf)} high-confidence findings detected",
            "action": "Complex case - senior radiologist review recommended"
        })

    # Check 4: Equity & bias check
    bias_flags = _bias_check(classification)
    flags.extend(bias_flags)

    # Overall safety status
    if is_critical:
        safety_level = "CRITICAL_REVIEW"
    elif requires_review:
        safety_level = "HUMAN_REVIEW"
    else:
        safety_level = "AI_CONFIDENT"

    return {
        "safety_level": safety_level,
        "requires_review": requires_review,
        "is_critical": is_critical,
        "confidence_adequate": top_confidence >= CONFIDENCE_THRESHOLD,
        "flags": flags,
        "ai_disclaimer": (
            "This AI-generated report is a decision support tool only. "
            "It does not replace clinical judgment or radiologist interpretation. "
            "All findings must be verified by a licensed radiologist before clinical use."
        ),
        "regulatory_note": "System designed per FDA Software as a Medical Device (SaMD) guidelines. "
                           "Not FDA-cleared for standalone diagnostic use."
    }


def _bias_check(classification: dict) -> list:
    """
    Check for potential demographic bias in AI output.
    Flags cases where patient demographics may affect model performance.
    CheXNet known limitation: trained predominantly on adult male population.
    """
    flags = []
    risks = classification.get("patient_risk_factors", [])

    for risk in risks:
        if "Pediatric" in risk:
            flags.append({
                "type": "DEMOGRAPHIC_BIAS",
                "message": "Pediatric patient: CheXNet trained on adult data, accuracy may be reduced",
                "action": "Use pediatric-specific AI model or senior radiologist review"
            })
        if "Female" in risk:
            flags.append({
                "type": "ARTIFACT_WARNING",
                "message": "Female patient: breast shadows may affect lower lung field assessment",
                "action": "Clinical correlation with physical exam recommended"
            })

    return flags
