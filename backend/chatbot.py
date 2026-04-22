"""
chatbot.py – Rule-based AI explanation engine for MediScan AI.

Generates structured, human-readable medical guidance based on the
prediction label and confidence score.  No external API keys required.
"""

from __future__ import annotations

import textwrap

# ─────────────────────────────────────────────────────────────────────────────
# Knowledge base
# ─────────────────────────────────────────────────────────────────────────────

_NORMAL_HIGH = """
**Interpretation**
Your chest X-ray analysis shows characteristics consistent with **normal, healthy lungs**.
The model detected no significant radiographic patterns associated with pneumonia.

**What This Means**
• Lung fields appear clear without evidence of consolidation or infiltrates
• No abnormal opacities or haziness detected in the lung regions
• The radiographic features match those of healthy pulmonary tissue

**Symptoms to Monitor**
Even with a normal result, seek medical attention if you experience:
• Persistent cough lasting more than 3 weeks
• Shortness of breath or difficulty breathing
• Chest pain or tightness
• Unexplained fever above 38°C (100.4°F)
• Fatigue accompanied by breathing difficulties

**Precautions & Recommendations**
✅ Maintain good respiratory hygiene (wash hands, avoid touching face)
✅ Stay up to date on pneumococcal and influenza vaccinations
✅ Avoid smoking and prolonged exposure to air pollutants
✅ Exercise regularly to strengthen lung capacity
✅ Stay well hydrated to keep mucous membranes healthy

**Next Steps**
1. Share this result with your healthcare provider for professional evaluation
2. Schedule routine check-ups as recommended by your doctor
3. Maintain a healthy lifestyle to support respiratory health
4. Seek immediate care if symptoms worsen or new symptoms develop
"""

_NORMAL_LOW = """
**Interpretation**
Your chest X-ray analysis shows features **mostly consistent with normal lungs**, 
though the model's confidence is moderate. Results should be interpreted with caution.

**What This Means**
• No strong indicators of pneumonia were detected
• Borderline confidence means subtle findings cannot be fully ruled out
• Clinical correlation is especially important in this case

**Symptoms to Monitor**
Watch closely for:
• Any new or worsening cough
• Fever, chills, or night sweats
• Shortness of breath or rapid breathing
• Chest pain when breathing deeply
• Unusual fatigue or weakness

**Precautions & Recommendations**
✅ Schedule an in-person evaluation with a radiologist or pulmonologist
✅ Do not rely solely on this AI result for medical decisions
✅ Rest adequately and stay hydrated
✅ Avoid strenuous activity if experiencing any respiratory symptoms
✅ Keep a symptom diary to share with your doctor

**Next Steps**
1. **Consult a doctor promptly** — moderate confidence requires professional review
2. Request a follow-up X-ray or additional imaging if recommended
3. Describe any symptoms to your physician in detail
4. Consider a pulmonary function test if symptoms persist
"""

_PNEUMONIA_HIGH = """
**Interpretation**
Your chest X-ray analysis shows radiographic features **strongly consistent with pneumonia**.
The model detected patterns such as lung consolidation or infiltrates that are typical 
indicators of a pulmonary infection.

**What This Means**
• Lung consolidation or opacity patterns detected — hallmarks of pneumonia
• These findings suggest fluid, mucus, or inflammatory tissue in the air sacs (alveoli)
• Immediate medical evaluation is strongly recommended

**Common Symptoms of Pneumonia**
You may be experiencing or may develop:
• High fever (38°C / 100.4°F or above) with chills
• Productive cough (with yellow, green, or blood-tinged mucus)
• Sharp chest pain that worsens when breathing or coughing
• Shortness of breath, especially with physical activity
• Rapid breathing and elevated heart rate
• Fatigue, weakness, and loss of appetite
• Nausea, vomiting, or diarrhea (more common in older adults)

**Precautions & Recommendations**
🚨 **This result requires urgent medical attention**
⚠️ Do NOT delay seeking professional care
✅ Rest as much as possible — avoid strenuous activity
✅ Stay well hydrated (water, clear broths, electrolyte drinks)
✅ Take any prescribed antibiotics or antivirals exactly as directed
✅ Use a humidifier to ease breathing
✅ Avoid smoking and secondhand smoke entirely
✅ Isolate from vulnerable individuals (elderly, immunocompromised)

**Next Steps**
1. **See a doctor immediately or visit an emergency clinic today**
2. Show this analysis result to your healthcare provider
3. Undergo confirmatory diagnosis (blood tests, sputum culture, CT scan if needed)
4. If breathing is severely laboured, call emergency services (112 / 911)
5. Follow prescribed treatment course completely — do not stop early
6. Schedule a follow-up X-ray 4–6 weeks after recovery to confirm clearance
"""

_PNEUMONIA_LOW = """
**Interpretation**
Your chest X-ray analysis shows **some features that may be consistent with pneumonia**, 
but the model's confidence is moderate. This result is uncertain and must be evaluated 
by a medical professional.

**What This Means**
• Possible early-stage or mild pneumonia indicators detected
• Low confidence could indicate atypical presentation, image quality, or borderline findings
• Professional radiological review is essential

**Symptoms to Watch For**
Seek immediate care if you have:
• Fever above 38°C (100.4°F)
• Difficulty breathing or chest pain
• Coughing up coloured or blood-tinged mucus
• Confusion or altered mental state (especially in elderly)
• Bluish lips or fingertips (sign of low oxygen)

**Precautions & Recommendations**
⚠️ Treat this result as a potential early warning
✅ Visit a doctor or urgent care centre as soon as possible
✅ Rest and avoid physically demanding activities
✅ Stay hydrated and maintain good nutrition
✅ Avoid self-medicating with antibiotics without a prescription
✅ Monitor your temperature and breathing rate regularly

**Next Steps**
1. **Consult a doctor today** — do not wait for symptoms to worsen
2. Bring this analysis report to your appointment
3. Request blood work (CBC, CRP) and sputum analysis
4. Follow physician guidance on imaging or treatment
5. Seek emergency care if breathing worsens significantly
"""

_INVALID = """
**Why Was the Image Rejected?**
MediScan AI is a specialised deep learning system trained exclusively on **chest X-ray
radiographs**. The image you uploaded does not match the expected characteristics of a
medical chest X-ray.

Common reasons for rejection:
• The image is a photograph (portrait, selfie, landscape, etc.)
• The image contains strong colours — X-rays are near-greyscale
• The image is a document, screenshot, or non-medical scan
• The X-ray is heavily overexposed, underexposed, or corrupted
• The file is a graphic, logo, or illustration

**What a Valid Chest X-ray Looks Like**
A proper chest radiograph has the following properties:
• **Greyscale** — almost no colour; white bones, grey soft tissue, dark air spaces
• **Moderate contrast** — neither fully black nor fully white
• **Frontal view** — lungs and rib cage clearly visible
• **Uniform background** — minimal bright colours or gradients

**How to Get a Correct Image**
1. Use a frontal chest X-ray (PA or AP view) from a hospital or clinic
2. Export the image as JPEG or PNG from DICOM viewing software
3. Ensure the file is the actual radiograph, not a photo of the lightbox
4. Avoid heavy filters, watermarks, or colour adjustments

**Next Steps**
• Obtain your chest X-ray from your healthcare provider or radiology department
• Re-upload the correct file and try again
• If you believe the rejection is a mistake, consult your healthcare provider directly
"""

_UNCERTAIN = """
**Why Is the Result Uncertain?**
MediScan AI uses a deep learning model to analyse chest X-ray images. For this scan,
the model's confidence score fell **below the reliability threshold of 70%**, meaning
it could not make a dependable distinction between normal and abnormal lung patterns.

This does **not** mean your lungs are healthy or unhealthy — it means the current
image did not provide enough signal for a confident prediction.

**Common Causes of Low Confidence**
• Poor image resolution or heavy compression artefacts
• Unusual patient positioning (oblique or lateral view instead of PA/AP frontal)
• Overexposure or underexposure of the radiograph
• Foreign objects, jewellery, or medical devices partially obscuring the lung fields
• Borderline findings that are genuinely ambiguous even for radiologists
• The image may be a partial scan or cropped X-ray

**What You Can Do**
1. **Re-upload a higher-quality image** — use the original DICOM-exported JPEG/PNG
2. **Use a frontal (PA or AP) chest X-ray** — not a lateral or oblique view
3. **Ensure good contrast** — avoid scans that appear very dark or washed out
4. **Remove obstructions** — if possible, obtain a scan without visible jewellery
5. **Try a different scan** — if you have multiple X-rays, try uploading another one

**Important Next Steps**
• Do **not** rely on this uncertain result for any medical decision
• Consult a radiologist or physician for a professional interpretation
• If you have symptoms of respiratory illness, seek medical attention regardless of this result
• Request a repeat chest X-ray if image quality is suspected to be the issue
"""
# ─────────────────────────────────────────────────────────────────────────────

def generate_explanation(label: str, confidence: float) -> str:
    """
    Generate a structured medical guidance string.

    Parameters
    ----------
    label      : "NORMAL", "PNEUMONIA", "INVALID", or "UNCERTAIN"
    confidence : prediction confidence as a percentage (e.g. 87.5); 0.0 for INVALID

    Returns
    -------
    Markdown-formatted explanation string.
    """
    label = label.upper().strip()
    high_confidence = confidence >= 75.0

    # --- INVALID: image not recognised as a chest X-ray ---
    if label == "INVALID":
        header = "## Image Validation Failed\n"
        body   = _INVALID
        return f"{header}\n{body.strip()}"

    # --- UNCERTAIN: model confidence below threshold ---
    if label == "UNCERTAIN":
        header = (
            f"## Model Result: UNCERTAIN\n"
            f"**Confidence:** {confidence:.1f}%  |  "
            f"**Certainty:** Low — below reliability threshold\n"
        )
        return f"{header}\n{_UNCERTAIN.strip()}"

    if label == "NORMAL":
        body = _NORMAL_HIGH if high_confidence else _NORMAL_LOW
        header = (
            f"## 🟢 Analysis Result: NORMAL\n"
            f"**Confidence:** {confidence:.1f}%  |  "
            f"**Certainty:** {'High' if high_confidence else 'Moderate'}\n"
        )
    else:
        body = _PNEUMONIA_HIGH if high_confidence else _PNEUMONIA_LOW
        header = (
            f"## 🔴 Analysis Result: PNEUMONIA DETECTED\n"
            f"**Confidence:** {confidence:.1f}%  |  "
            f"**Certainty:** {'High' if high_confidence else 'Moderate'}\n"
        )

    disclaimer = textwrap.dedent("""
        ---
        > ⚕️ **Medical Disclaimer:** This analysis is generated by an AI model and is 
        > intended for educational and informational purposes only. It is **NOT a substitute 
        > for professional medical diagnosis, advice, or treatment**. Always consult a 
        > qualified healthcare professional for any medical concerns.
    """)

    return f"{header}\n{body.strip()}\n{disclaimer.strip()}"
