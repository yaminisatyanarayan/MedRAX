"""
PDF Report Generator for MediBridge
====================================
Generates a professional clinical handoff PDF that patients can take
to their doctor. Contains the original X-ray, raw probability findings,
natural-language explanation in the user's chosen language, and
appropriate medical disclaimers.

Part of the MediBridge contribution layer.
"""

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.colors import HexColor, white
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image as RLImage,
    Table, TableStyle, PageBreak
)
from datetime import datetime
import os
from typing import List, Tuple


def generate_pdf_report(
    image_path: str,
    explanation: str,
    disease_probs: List[Tuple[str, float]],
    language: str = "english",
    output_dir: str = "reports"
) -> str:
    """
    Generate a clinical handoff PDF report.

    Args:
        image_path: Path to the original X-ray
        explanation: The natural-language explanation (in target language)
        disease_probs: List of (disease, probability) tuples
        language: The language the explanation is in
        output_dir: Where to save the PDF

    Returns:
        Path to the generated PDF
    """
    os.makedirs(output_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    pdf_path = os.path.join(output_dir, f"medibridge_report_{timestamp}.pdf")

    doc = SimpleDocTemplate(
        pdf_path, pagesize=A4,
        leftMargin=2*cm, rightMargin=2*cm,
        topMargin=2*cm, bottomMargin=2*cm,
        title="MediBridge Clinical Report"
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'CustomTitle', parent=styles['Title'],
        fontSize=20, textColor=HexColor('#1F3864'),
        alignment=TA_CENTER, spaceAfter=8
    )
    subtitle_style = ParagraphStyle(
        'CustomSubtitle', parent=styles['Normal'],
        fontSize=11, textColor=HexColor('#7F8C8D'),
        alignment=TA_CENTER, spaceAfter=20
    )
    h2_style = ParagraphStyle(
        'CustomH2', parent=styles['Heading2'],
        fontSize=14, textColor=HexColor('#2C3E50'),
        spaceBefore=14, spaceAfter=8
    )
    body_style = ParagraphStyle(
        'CustomBody', parent=styles['Normal'],
        fontSize=10.5, leading=15,
        alignment=TA_JUSTIFY, spaceAfter=8
    )
    disclaimer_style = ParagraphStyle(
        'CustomDisclaimer', parent=styles['Normal'],
        fontSize=9, leading=12, textColor=HexColor('#C0392B'),
        spaceAfter=8
    )

    story = []

    # Header
    story.append(Paragraph("MediBridge Clinical Report", title_style))
    story.append(Paragraph(
        f"Generated on {datetime.now().strftime('%d %B %Y at %I:%M %p')}",
        subtitle_style
    ))

    # Disclaimer box
    disclaimer_table = Table([[
        Paragraph(
            "<b>MEDICAL DISCLAIMER:</b> This is an AI-generated "
            "preliminary report from a research prototype. It is NOT "
            "a medical diagnosis. Please consult a qualified radiologist "
            "or physician before making any clinical decisions.",
            disclaimer_style
        )
    ]], colWidths=[16*cm])
    disclaimer_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), HexColor('#FDEDEC')),
        ('BOX', (0,0), (-1,-1), 1, HexColor('#C0392B')),
        ('LEFTPADDING', (0,0), (-1,-1), 12),
        ('RIGHTPADDING', (0,0), (-1,-1), 12),
        ('TOPPADDING', (0,0), (-1,-1), 10),
        ('BOTTOMPADDING', (0,0), (-1,-1), 10),
    ]))
    story.append(disclaimer_table)
    story.append(Spacer(1, 14))

    # X-Ray image
    story.append(Paragraph("X-Ray Image", h2_style))
    if os.path.isfile(image_path):
        try:
            img = RLImage(image_path, width=10*cm, height=10*cm, kind='proportional')
            img.hAlign = 'CENTER'
            story.append(img)
        except Exception as e:
            story.append(Paragraph(f"Image could not be embedded: {e}", body_style))
    else:
        story.append(Paragraph("(Image file not available for embedding)", body_style))
    story.append(Spacer(1, 14))

    # Findings table
    story.append(Paragraph("Raw Model Findings (DenseNet-121)", h2_style))

    table_data = [["Condition", "Confidence Score", "Interpretation"]]
    for disease, prob in disease_probs:
        if prob >= 0.7:
            interp = "HIGH"
        elif prob >= 0.4:
            interp = "MODERATE"
        elif prob >= 0.2:
            interp = "LOW"
        else:
            interp = "Very Low"
        table_data.append([disease, f"{prob:.3f}", interp])

    findings_table = Table(table_data, colWidths=[7*cm, 4*cm, 5*cm])
    findings_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), HexColor('#1F3864')),
        ('TEXTCOLOR', (0,0), (-1,0), white),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE', (0,0), (-1,0), 11),
        ('FONTSIZE', (0,1), (-1,-1), 10),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('GRID', (0,0), (-1,-1), 0.5, HexColor('#BDC3C7')),
        ('LEFTPADDING', (0,0), (-1,-1), 10),
        ('RIGHTPADDING', (0,0), (-1,-1), 10),
        ('TOPPADDING', (0,0), (-1,-1), 8),
        ('BOTTOMPADDING', (0,0), (-1,-1), 8),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [white, HexColor('#F8FAFB')]),
    ]))
    story.append(findings_table)
    story.append(Spacer(1, 18))

    # AI explanation
    story.append(Paragraph(
        f"AI-Generated Explanation (Language: {language.title()})",
        h2_style
    ))
    explanation_html = explanation.replace('\n', '<br/>')
    story.append(Paragraph(explanation_html, body_style))
    story.append(Spacer(1, 14))

    # Doctor section
    story.append(Paragraph("For Doctor's Review", h2_style))
    doctor_table = Table([
        ["Doctor's Name:", "_" * 40],
        ["Date of Consultation:", "_" * 40],
        ["Doctor's Notes:", ""],
        ["", "_" * 60],
        ["", "_" * 60],
        ["", "_" * 60],
        ["Doctor's Signature:", "_" * 40],
    ], colWidths=[5*cm, 11*cm])
    doctor_table.setStyle(TableStyle([
        ('FONTSIZE', (0,0), (-1,-1), 10),
        ('TOPPADDING', (0,0), (-1,-1), 6),
        ('BOTTOMPADDING', (0,0), (-1,-1), 6),
    ]))
    story.append(doctor_table)
    story.append(Spacer(1, 14))

    # Footer
    footer_style = ParagraphStyle(
        'CustomFooter', parent=styles['Normal'],
        fontSize=8, textColor=HexColor('#95A5A6'),
        alignment=TA_CENTER
    )
    story.append(Paragraph(
        "Generated by MediBridge — built on top of MedRAX "
        "(Fallahpour et al., ICML 2025).<br/>"
        "Research prototype. Not for clinical decision-making.",
        footer_style
    ))

    doc.build(story)
    return pdf_path


if __name__ == "__main__":
    test_probs = [
        ("Pneumonia", 0.87),
        ("Cardiomegaly", 0.31),
        ("Effusion", 0.18),
        ("Atelectasis", 0.12),
        ("Edema", 0.08),
    ]
    test_explanation = (
        "Based on the analysis, there are signs of pneumonia in the "
        "right lower lung area. The probability is high at 87 percent. "
        "Please consult a doctor for proper diagnosis and treatment."
    )
    import sys
    img_path = sys.argv[1] if len(sys.argv) > 1 else "test_xrays/sample.png"
    pdf = generate_pdf_report(img_path, test_explanation, test_probs, "english")
    print(f"PDF generated: {pdf}")
