import io
import cv2
import numpy as np
from PIL import Image
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

def cv2_to_rl_image(cv2_img, width=160, height=160):
    img_rgb = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB) if len(cv2_img.shape) == 3 and cv2_img.shape[2] == 3 else cv2_img
    pil_img = Image.fromarray(img_rgb)
    img_buffer = io.BytesIO()
    pil_img.save(img_buffer, format="PNG")
    img_buffer.seek(0)
    return RLImage(img_buffer, width=width, height=height)

def generate_pdf_report(filename, primary_class, primary_prob, secondary_class, 
                        secondary_prob, coverage_pct, latency_ms, img_input, 
                        img_gradcam, img_roi, patient_id="PX-89402", scan_type="T1-Weighted Contrast"):
    
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36
    )
    
    story = []
    styles = getSampleStyleSheet()
    
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontSize=18,
        leading=22,
        textColor=colors.HexColor('#0F172A'),
        spaceAfter=4
    )
    
    subtitle_style = ParagraphStyle(
        'DocSubTitle',
        parent=styles['Normal'],
        fontSize=10,
        leading=12,
        textColor=colors.HexColor('#475569'),
        spaceAfter=15
    )

    header_text_style = ParagraphStyle(
        'HeaderTextStyle',
        parent=styles['Normal'],
        fontSize=9,
        leading=12,
        textColor=colors.HexColor('#1E293B')
    )

    header_bold_style = ParagraphStyle(
        'HeaderBoldStyle',
        parent=styles['Normal'],
        fontSize=9,
        leading=12,
        fontName='Helvetica-Bold',
        textColor=colors.HexColor('#0F172A')
    )

    # 1. Header Banner
    story.append(Paragraph("<b>NEUROSCAN AI | RADIOLOGY DIAGNOSTIC REPORT</b>", title_style))
    story.append(Paragraph("Computer-Aided Diagnostic (CAD) Neural Explainability Analysis", subtitle_style))
    story.append(Spacer(1, 5))

    # 2. Patient & Scan Metadata Table
    meta_data = [
        [
            Paragraph("<b>Patient ID:</b>", header_bold_style), Paragraph(str(patient_id), header_text_style),
            Paragraph("<b>Scan Sequence:</b>", header_bold_style), Paragraph(str(scan_type), header_text_style)
        ],
        [
            Paragraph("<b>File Name:</b>", header_bold_style), Paragraph(str(filename), header_text_style),
            Paragraph("<b>Analysis Latency:</b>", header_bold_style), Paragraph(f"{latency_ms:.1f} ms", header_text_style)
        ]
    ]
    
    meta_table = Table(meta_data, colWidths=[100, 160, 100, 180])
    meta_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#F1F5F9')),
        ('BOX', (0,0), (-1,-1), 1, colors.HexColor('#CBD5E1')),
        ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor('#E2E8F0')),
        ('TOPPADDING', (0,0), (-1,-1), 6),
        ('BOTTOMPADDING', (0,0), (-1,-1), 6),
        ('LEFTPADDING', (0,0), (-1,-1), 8),
        ('RIGHTPADDING', (0,0), (-1,-1), 8),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 15))

    # 3. Quantitative Findings Table
    status_color = "#DC2626" if primary_class.upper() not in ["NOTUMOR", "NO TUMOR"] else "#16A34A"
    
    findings_data = [
        [
            Paragraph("<b>Primary Prediction</b>", header_bold_style),
            Paragraph(f"<font color='{status_color}'><b>{primary_class.upper()}</b></font>", header_bold_style),
            Paragraph("<b>Confidence:</b>", header_bold_style),
            Paragraph(f"<b>{primary_prob:.2f}%</b>", header_text_style)
        ],
        [
            Paragraph("<b>Secondary Differential</b>", header_bold_style),
            Paragraph(secondary_class.upper(), header_text_style),
            Paragraph("<b>Differential Prob:</b>", header_bold_style),
            Paragraph(f"{secondary_prob:.2f}%", header_text_style)
        ],
        [
            Paragraph("<b>Lesion Slice Area</b>", header_bold_style),
            Paragraph(f"{coverage_pct:.2f}% of brain tissue", header_text_style),
            Paragraph("<b>Explainability:</b>", header_bold_style),
            Paragraph("Grad-CAM + ROI Bounding", header_text_style)
        ]
    ]
    
    findings_table = Table(findings_data, colWidths=[130, 130, 110, 170])
    findings_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#FFFFFF')),
        ('BOX', (0,0), (-1,-1), 1, colors.HexColor('#94A3B8')),
        ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor('#CBD5E1')),
        ('TOPPADDING', (0,0), (-1,-1), 6),
        ('BOTTOMPADDING', (0,0), (-1,-1), 6),
        ('LEFTPADDING', (0,0), (-1,-1), 8),
        ('RIGHTPADDING', (0,0), (-1,-1), 8),
    ]))
    story.append(findings_table)
    story.append(Spacer(1, 15))

    # 4. Multi-Modal Visual Output Comparison Panel
    story.append(Paragraph("<b>NEURAL VISUAL EXPLAINABILITY OUTPUTS</b>", header_bold_style))
    story.append(Spacer(1, 6))
    
    rl_img_input = cv2_to_rl_image(img_input, width=160, height=160)
    rl_img_gradcam = cv2_to_rl_image(img_gradcam, width=160, height=160)
    rl_img_roi = cv2_to_rl_image(img_roi, width=160, height=160)
    
    img_table_data = [
        [rl_img_input, rl_img_gradcam, rl_img_roi],
        [
            Paragraph("<b>1. Preprocessed Input MRI</b>", header_text_style),
            Paragraph("<b>2. Grad-CAM Heatmap</b>", header_text_style),
            Paragraph("<b>3. ROI Boundary Box</b>", header_text_style)
        ]
    ]
    
    img_table = Table(img_table_data, colWidths=[180, 180, 180])
    img_table.setStyle(TableStyle([
        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('TOPPADDING', (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
    ]))
    story.append(img_table)
    story.append(Spacer(1, 15))

    # 5. Clinical Impression Box
    if primary_class.upper() in ["NOTUMOR", "NO TUMOR"]:
        impression_text = f"Baseline MRI scan evaluated. Brain parenchyma appears within normal limits. No space-occupying mass detected on {scan_type} sequence."
        box_bg = "#F0FDF4"
        box_border = "#16A34A"
    else:
        impression_text = f"CAD system detected localized focal hyperintensity consistent with {primary_class.upper()} occupying approximately {coverage_pct:.1f}% cross-sectional area. Immediate radiological correlation recommended."
        box_bg = "#FEF2F2"
        box_border = "#DC2626"

    impression_data = [[
        Paragraph(f"<b>CLINICAL IMPRESSION:</b><br/>{impression_text}", header_text_style)
    ]]
    
    impression_table = Table(impression_data, colWidths=[540])
    impression_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor(box_bg)),
        ('BOX', (0,0), (-1,-1), 1, colors.HexColor(box_border)),
        ('TOPPADDING', (0,0), (-1,-1), 8),
        ('BOTTOMPADDING', (0,0), (-1,-1), 8),
        ('LEFTPADDING', (0,0), (-1,-1), 10),
        ('RIGHTPADDING', (0,0), (-1,-1), 10),
    ]))
    story.append(impression_table)

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()