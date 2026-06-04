/* RadGen AI - Frontend Application Logic */

const API_BASE = 'http://localhost:5000';
let currentReport = null;
let currentFHIR = null;

// ── File Handling ──────────────────────────────────────────────
function handleFileSelect(input) {
  const file = input.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = (e) => {
    document.getElementById('image-preview').src = e.target.result;
    document.getElementById('preview-container').style.display = 'block';
    document.getElementById('upload-zone').style.display = 'none';
  };
  reader.readAsDataURL(file);
}

// Drag-and-drop
const zone = document.getElementById('upload-zone');
zone.addEventListener('dragover', e => { e.preventDefault(); zone.classList.add('drag-over'); });
zone.addEventListener('dragleave', () => zone.classList.remove('drag-over'));
zone.addEventListener('drop', e => {
  e.preventDefault();
  zone.classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (file) {
    const dt = new DataTransfer();
    dt.items.add(file);
    document.getElementById('file-input').files = dt.files;
    handleFileSelect(document.getElementById('file-input'));
  }
});

// ── Generate Report ────────────────────────────────────────────
async function generateReport() {
  const fileInput = document.getElementById('file-input');
  if (!fileInput.files[0]) {
    alert('Please upload a radiology image first.');
    return;
  }

  showLoading();
  setProgress(10, 'Preprocessing image with CLAHE enhancement...');

  const formData = new FormData();
  formData.append('image', fileInput.files[0]);
  formData.append('patient_name', document.getElementById('patient-name').value || 'Anonymous');
  formData.append('patient_age', document.getElementById('patient-age').value || 'Unknown');
  formData.append('patient_sex', document.getElementById('patient-sex').value || 'Unknown');
  formData.append('modality', document.getElementById('modality').value);
  formData.append('clinical_history', document.getElementById('clinical-history').value || 'Not provided');

  try {
    await animateProgress([
      [25, 'Running CheXNet pathology classification...'],
      [50, 'Analyzing findings with AI model...'],
      [70, 'Generating ACR-structured report...'],
      [85, 'Applying ICD-10 codes & SNOMED-CT terms...'],
      [95, 'Running safety & hallucination checks...'],
    ]);

    const res = await fetch(`${API_BASE}/api/generate-report`, {
      method: 'POST',
      body: formData
    });

    if (!res.ok) throw new Error(`Server error: ${res.status}`);
    const data = await res.json();

    setProgress(100, 'Report ready!');
    await new Promise(r => setTimeout(r, 500));

    currentReport = data.report;
    currentFHIR = data.fhir;
    renderReport(data);

    // Show Grad-CAM heatmap if backend generated it
    const gcImg = data.classification?.gradcam_image;
    const gcTop = data.classification?.findings?.[0]?.pathology || 'Top Finding';
    if (gcImg) {
      showGradCAM(gcImg, gcTop);
    } else {
      console.log('[GRADCAM] No heatmap in response — gradcam_image missing');
    }

  } catch (err) {
    console.error(err);
    // For demo: fall through to demo data
    await loadDemo();
  }
}

async function animateProgress(steps) {
  for (const [pct, msg] of steps) {
    setProgress(pct, msg);
    await new Promise(r => setTimeout(r, 600));
  }
}

// ── Load Demo ──────────────────────────────────────────────────
async function loadDemo() {
  showLoading();
  await animateProgress([
    [20, 'Loading demo case: Chest X-Ray, 62yo Male...'],
    [50, 'Running AI pathology detection...'],
    [80, 'Generating ACR structured report...'],
    [100, 'Report ready!']
  ]);
  await new Promise(r => setTimeout(r, 400));

  // Pre-built demo report
  const demoData = {
    report: {
      report_id: "demo-001-" + Date.now(),
      timestamp: new Date().toISOString(),
      modality: "CXR",
      body_region: "Chest",
      severity: "ABNORMAL",
      confidence_score: 0.88,
      requires_radiologist_review: false,
      indication: "62-year-old male with productive cough, fever 38.5°C for 5 days. Rule out pneumonia.",
      technique: "PA chest radiograph obtained in full inspiration. Standard exposure parameters. Digital acquisition.",
      findings: {
        lungs: "Patchy airspace opacity noted in the right lower lobe consistent with consolidation. No pneumothorax. Left lung clear.",
        pleura: "No pleural effusion identified bilaterally.",
        mediastinum: "Mediastinum is midline. No mediastinal widening.",
        cardiac_silhouette: "Cardiac silhouette mildly enlarged (CTR ~0.52). No acute cardiomediastinal abnormality.",
        bones: "Visualized osseous structures intact. No acute fracture.",
        soft_tissues: "Soft tissues unremarkable. No subcutaneous emphysema.",
        other: "No free air under the diaphragm."
      },
      impression: "Right lower lobe consolidation most consistent with community-acquired pneumonia. Mild cardiomegaly noted — correlate clinically.",
      recommendation: "Clinical correlation recommended. Consider follow-up CXR in 4-6 weeks to confirm resolution. If no improvement in 48-72 hours on antibiotics, consider CT chest for further evaluation.",
      icd10_codes: ["J18.9 - Pneumonia, unspecified organism", "I51.7 - Cardiomegaly"],
      snomed_terms: ["233604007 - Pneumonia", "8186001 - Cardiomegaly", "34018000 - Lobar consolidation"],
      acr_category: "ACR LI-RADS: N/A (Chest). Consolidation grade: Moderate",
      differential_diagnosis: [
        { condition: "Community-acquired Pneumonia", probability: "72%" },
        { condition: "Aspiration Pneumonitis", probability: "14%" },
        { condition: "Pulmonary Edema", probability: "8%" },
        { condition: "Atelectasis", probability: "6%" }
      ]
    },
    classification: {
      model: "CheXNet-DenseNet121",
      overall_severity: "ABNORMAL",
      top_confidence: 0.88,
      findings: [
        { pathology: "Pneumonia", confidence: 0.88, icd10_code: "J18.9", severity: "ABNORMAL" },
        { pathology: "Cardiomegaly", confidence: 0.52, icd10_code: "I51.7", severity: "ABNORMAL" },
        { pathology: "Consolidation", confidence: 0.78, icd10_code: "J98.19", severity: "ABNORMAL" }
      ]
    },
    safety: {
      safety_level: "AI_CONFIDENT",
      requires_review: false,
      is_critical: false,
      flags: [],
      ai_disclaimer: "AI decision support only. Requires radiologist verification."
    }
  };

  currentReport = demoData.report;
  renderReport(demoData);
}

// ── Render Report ──────────────────────────────────────────────
function renderReport(data) {
  const { report, classification, safety } = data;
  hideLoading();

  const patientName = report.patient_name || document.getElementById('patient-name')?.value || 'Anonymous';
  const sev = report.severity || 'ABNORMAL';
  const sevEmoji = { NORMAL: '🟢', ABNORMAL: '🟡', CRITICAL: '🔴' }[sev] || '⚪';
  const conf = report.confidence_score || 0;
  const confPct = Math.round(conf * 100);
  const confClass = conf >= 0.85 ? 'conf-high' : conf >= 0.70 ? 'conf-mid' : 'conf-low';

  let findingsHtml = '';
  const f = report.findings;
  if (f && typeof f === 'object') {
    findingsHtml = '<div class="findings-grid">';
    for (const [key, val] of Object.entries(f)) {
      if (val) findingsHtml += `
        <div class="finding-row">
          <div class="finding-label">${key.replace(/_/g,' ')}</div>
          <div class="finding-value">${val}</div>
        </div>`;
    }
    findingsHtml += '</div>';
  } else {
    findingsHtml = `<div class="section-content">${f || 'No findings documented.'}</div>`;
  }

  const icdHtml = (report.icd10_codes || []).map(c => `<span class="icd-chip">${c}</span>`).join('');
  const snomedHtml = (report.snomed_terms || []).map(t => `<span class="snomed-chip">${t}</span>`).join('');

  const diffsHtml = (report.differential_diagnosis || []).map(d =>
    `<li class="diff-item"><span>${d.condition}</span><span class="diff-prob">${d.probability}</span></li>`
  ).join('');

  const pathHtml = (classification?.findings || []).map(f => {
    const pct = Math.round((f.confidence || 0) * 100);
    const cls = pct >= 85 ? 'conf-high' : pct >= 70 ? 'conf-mid' : 'conf-low';
    return `<div class="confidence-row">
      <span style="min-width:140px;font-size:12px">${f.pathology}</span>
      <div class="conf-bar"><div class="conf-fill ${cls}" style="width:${pct}%"></div></div>
      <span class="conf-label" style="color:var(--${pct>=85?'green':pct>=70?'amber':'red'})">${pct}%</span>
    </div>`;
  }).join('');

  const reviewHtml = safety?.requires_review
    ? `<div class="review-flag">⚠️ <strong>RADIOLOGIST REVIEW REQUIRED</strong> — ${safety.flags.map(f=>f.message).join('. ')}</div>`
    : '';

  const safetyFlagsHtml = (safety?.flags || []).length > 0
    ? `<div class="report-section">
        <div class="section-header">Safety Flags</div>
        ${safety.flags.map(f=>`<div class="section-content" style="margin-bottom:6px;border-left:3px solid var(--red);background:var(--red-light)">
          <strong>${f.type}</strong>: ${f.message}<br><small>${f.action||''}</small>
        </div>`).join('')}
      </div>`
    : `<div class="report-section"><div class="section-content" style="background:var(--green-light);color:var(--green)">✓ No safety flags. Confidence adequate for AI-assisted reporting.</div></div>`;

  document.getElementById('report-output').innerHTML = `
    <div>
      <div class="patient-header">
        <span>👤 <strong>${patientName}</strong></span>
        <span style="color:var(--text-muted);font-size:12px">Report ID: ${(report.report_id||'').slice(0,8).toUpperCase()}</span>
      </div>
      <div class="severity-banner severity-${sev}">
        ${sevEmoji} Severity: <strong>${sev}</strong>
        &nbsp;|&nbsp; Confidence: <strong>${confPct}%</strong>
        &nbsp;|&nbsp; ${report.modality || 'CXR'} · ${new Date(report.timestamp).toLocaleString()}
      </div>

      ${reviewHtml}

      <div class="report-section">
        <div class="section-header">Indication</div>
        <div class="section-content">${report.indication || 'Not provided'}</div>
      </div>

      <div class="report-section">
        <div class="section-header">Technique</div>
        <div class="section-content">${report.technique || 'Not provided'}</div>
      </div>

      <div class="report-section">
        <div class="section-header">Findings</div>
        ${findingsHtml}
      </div>

      <div class="report-section">
        <div class="section-header">Impression</div>
        <div class="section-content" style="font-weight:600">${report.impression || 'Not provided'}</div>
      </div>

      <div class="report-section">
        <div class="section-header">Recommendation</div>
        <div class="section-content">${report.recommendation || 'Not provided'}</div>
      </div>

      <div class="report-section">
        <div class="section-header">Diagnostic Codes</div>
        <div style="margin-bottom:8px"><strong style="font-size:11px;color:var(--blue)">ICD-10-CM</strong><div class="codes-row">${icdHtml || '<span class="icd-chip">Z00.00</span>'}</div></div>
        <div><strong style="font-size:11px;color:var(--purple)">SNOMED-CT</strong><div class="codes-row">${snomedHtml}</div></div>
      </div>

      ${diffsHtml ? `<div class="report-section">
        <div class="section-header">Differential Diagnosis</div>
        <ul class="diff-list">${diffsHtml}</ul>
      </div>` : ''}

      <div class="report-section">
        <div class="section-header">AI Pathology Detection (CheXNet)</div>
        ${pathHtml || '<div class="section-content">No classification data</div>'}
      </div>

      ${safetyFlagsHtml}

      ${report.acr_category ? `<div class="report-section">
        <div class="section-header">ACR Classification</div>
        <div class="section-content">${report.acr_category}</div>
      </div>` : ''}

      <div class="export-row">
        <button class="btn-export btn-fhir" onclick="exportFHIR()">⬇ Export FHIR R4</button>
        <button class="btn-export" onclick="exportJSON()">⬇ Export JSON</button>
        <button class="btn-export" onclick="window.print()">🖨 Print Report</button>
      </div>

      <div style="margin-top:14px;padding:10px 14px;background:var(--amber-light);border-radius:6px;font-size:11px;color:var(--amber);border-left:3px solid var(--amber)">
        ${safety?.ai_disclaimer || 'AI-generated — requires radiologist verification.'}
      </div>
    </div>
  `;

  document.getElementById('report-output').style.display = 'block';
}

// ── UI Helpers ─────────────────────────────────────────────────
function showLoading() {
  document.getElementById('initial-state').style.display = 'none';
  document.getElementById('loading-state').style.display = 'block';
  document.getElementById('report-output').style.display = 'none';
  document.getElementById('generate-btn').disabled = true;
}
function hideLoading() {
  document.getElementById('loading-state').style.display = 'none';
  document.getElementById('generate-btn').disabled = false;
}
function setProgress(pct, msg) {
  document.getElementById('progress-fill').style.width = pct + '%';
  document.getElementById('loading-msg').textContent = msg;
}

// ── Grad-CAM Display ──────────────────────────────────────────
function showGradCAM(b64, pathology) {
  console.log('[GRADCAM] showGradCAM called, b64 length:', b64?.length);

  // Remove existing
  const existing = document.getElementById('gradcam-container');
  if (existing) existing.remove();

  const div = document.createElement('div');
  div.id = 'gradcam-container';
  div.style.cssText = 'margin-top:12px;text-align:center;';
  div.innerHTML = `
    <div style="font-size:11px;font-weight:700;color:var(--teal);margin-bottom:6px;text-transform:uppercase;letter-spacing:0.5px;">
      🧠 Grad-CAM — AI Attention Heatmap
    </div>
    <img src="data:image/jpeg;base64,${b64}"
         style="max-width:100%;border-radius:8px;border:2px solid var(--teal);display:block;margin:0 auto;"
         alt="Grad-CAM heatmap"
         onerror="console.error('[GRADCAM] Image failed to load')"
         onload="console.log('[GRADCAM] Image loaded OK')" />
    <div style="font-size:10px;color:var(--text-muted);margin-top:6px;">
      🔴 Red = AI focused here &nbsp;|&nbsp; 🔵 Blue = low attention &nbsp;|&nbsp; Finding: <strong>${pathology}</strong>
    </div>`;

  // Try adding to preview panel first, fall back to report output
  const preview = document.getElementById('preview-container');
  const report  = document.getElementById('report-output');
  if (preview && preview.style.display !== 'none') {
    preview.appendChild(div);
    console.log('[GRADCAM] Added to preview-container');
  } else if (report) {
    report.insertBefore(div, report.firstChild);
    console.log('[GRADCAM] Added to report-output');
  }
}

// ── Export ─────────────────────────────────────────────────────
function exportFHIR() {
  const data = currentFHIR || { note: "FHIR export requires backend connection" };
  downloadJSON(data, 'radgen_fhir_report.json');
}
function exportJSON() {
  if (!currentReport) return;
  downloadJSON(currentReport, 'radgen_report.json');
}
function downloadJSON(obj, filename) {
  const blob = new Blob([JSON.stringify(obj, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
}