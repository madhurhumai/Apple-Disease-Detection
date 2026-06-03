"""
Report Route - PDF Report Generation
=====================================
Generates downloadable PDF reports with analysis results.
"""

import os
from datetime import datetime
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

router = APIRouter()

REPORTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "reports")
os.makedirs(REPORTS_DIR, exist_ok=True)


@router.get("/report")
async def generate_report(
    image_id: str = Query(..., description="Image ID"),
    disease: str = Query("Unknown", description="Disease name"),
    confidence: float = Query(0.0, description="Confidence score"),
    severity: float = Query(0.0, description="Severity percentage"),
    yield_category: str = Query("Unknown", description="Yield category"),
    yield_percentage: float = Query(0.0, description="Yield percentage"),
):
    """
    Generate a PDF report with complete analysis results.
    
    Returns: Downloadable PDF file
    """
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.lib import colors
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import inch
    except ImportError:
        # If reportlab is not installed, return a simple text response
        raise HTTPException(
            status_code=500,
            detail="reportlab not installed. Install with: pip install reportlab"
        )
    
    # ── Create PDF ──────────────────────────────────────────────────────
    report_filename = f"report_{image_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    report_path = os.path.join(REPORTS_DIR, report_filename)
    
    doc = SimpleDocTemplate(report_path, pagesize=letter)
    styles = getSampleStyleSheet()
    elements = []
    
    # Title style
    title_style = ParagraphStyle(
        "CustomTitle",
        parent=styles["Title"],
        fontSize=24,
        spaceAfter=30,
        textColor=colors.HexColor("#166534"),
    )
    
    # Header style
    header_style = ParagraphStyle(
        "CustomHeader",
        parent=styles["Heading2"],
        fontSize=16,
        spaceAfter=12,
        textColor=colors.HexColor("#15803d"),
    )
    
    # Title
    elements.append(Paragraph("🍎 Apple Disease Detection Report", title_style))
    elements.append(Spacer(1, 12))
    
    # Report info
    elements.append(Paragraph(f"Generated: {datetime.now().strftime('%B %d, %Y at %I:%M %p')}", styles["Normal"]))
    elements.append(Paragraph(f"Image ID: {image_id}", styles["Normal"]))
    elements.append(Spacer(1, 24))
    
    # Disease Classification
    elements.append(Paragraph("Disease Classification", header_style))
    classification_data = [
        ["Parameter", "Value"],
        ["Disease Detected", disease],
        ["Confidence Score", f"{confidence}%"],
    ]
    classification_table = Table(classification_data, colWidths=[2.5 * inch, 4 * inch])
    classification_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#166534")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ALIGN", (0, 0), (-1, -1), "LEFT"),
        ("FONTSIZE", (0, 0), (-1, -1), 11),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#f0fdf4"), colors.white]),
    ]))
    elements.append(classification_table)
    elements.append(Spacer(1, 24))
    
    # Severity Assessment
    elements.append(Paragraph("Severity Assessment", header_style))
    severity_data = [
        ["Parameter", "Value"],
        ["Severity Percentage", f"{severity}%"],
        ["Severity Level", "Low" if severity < 10 else "Moderate" if severity < 30 else "High"],
    ]
    severity_table = Table(severity_data, colWidths=[2.5 * inch, 4 * inch])
    severity_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#166534")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ALIGN", (0, 0), (-1, -1), "LEFT"),
        ("FONTSIZE", (0, 0), (-1, -1), 11),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#f0fdf4"), colors.white]),
    ]))
    elements.append(severity_table)
    elements.append(Spacer(1, 24))
    
    # Yield Prediction
    elements.append(Paragraph("Yield Prediction", header_style))
    yield_data = [
        ["Parameter", "Value"],
        ["Yield Category", yield_category],
        ["Expected Yield", f"{yield_percentage}% of normal"],
    ]
    yield_table = Table(yield_data, colWidths=[2.5 * inch, 4 * inch])
    yield_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#166534")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ALIGN", (0, 0), (-1, -1), "LEFT"),
        ("FONTSIZE", (0, 0), (-1, -1), 11),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#f0fdf4"), colors.white]),
    ]))
    elements.append(yield_table)
    elements.append(Spacer(1, 36))
    
    # Footer
    elements.append(Paragraph(
        "This report was generated by the Apple Disease Detection System. "
        "Results are AI-generated and should be confirmed by an agricultural expert.",
        styles["Italic"],
    ))
    
    doc.build(elements)
    
    return FileResponse(
        report_path,
        media_type="application/pdf",
        filename=report_filename,
    )
