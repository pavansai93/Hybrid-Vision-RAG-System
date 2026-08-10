"""
Generates a generic sample PDF with mixed content (text + table + chart
image) so parser.py can be tested end-to-end without needing a real
client document.

Run: python tests/make_sample_pdf.py
Output: tests/sample.pdf
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from pathlib import Path

OUT_DIR = Path(__file__).parent
CHART_PATH = OUT_DIR / "_sample_chart.png"
PDF_PATH = OUT_DIR / "sample.pdf"


def make_chart():
    quarters = ["Q1", "Q2", "Q3", "Q4"]
    revenue = [120, 150, 135, 180]
    plt.figure(figsize=(5, 3))
    plt.bar(quarters, revenue, color="#4C72B0")
    plt.title("Quarterly Revenue (in $1000s)")
    plt.ylabel("Revenue")
    plt.tight_layout()
    plt.savefig(CHART_PATH, dpi=150)
    plt.close()


def make_pdf():
    make_chart()
    doc = SimpleDocTemplate(str(PDF_PATH), pagesize=letter)
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("Quarterly Business Report", styles["Title"]))
    story.append(Spacer(1, 12))
    story.append(Paragraph(
        "This report summarizes company performance across the four "
        "quarters of the fiscal year. Revenue grew steadily except for "
        "a dip in Q3 due to seasonal factors. The team expanded headcount "
        "and launched two new product lines during this period.",
        styles["Normal"],
    ))
    story.append(Spacer(1, 20))

    story.append(Paragraph("Revenue Chart", styles["Heading2"]))
    story.append(Image(str(CHART_PATH), width=350, height=210))
    story.append(Spacer(1, 20))

    story.append(Paragraph("Department Headcount", styles["Heading2"]))
    table_data = [
        ["Department", "Q1", "Q2", "Q3", "Q4"],
        ["Engineering", "12", "14", "15", "18"],
        ["Sales", "8", "9", "9", "11"],
        ["Marketing", "4", "5", "5", "6"],
        ["Support", "6", "6", "7", "8"],
    ]
    t = Table(table_data, colWidths=[100, 60, 60, 60, 60])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4C72B0")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
    ]))
    story.append(t)
    story.append(Spacer(1, 20))

    story.append(Paragraph(
        "Engineering headcount grew the fastest, reflecting investment "
        "in the two new product lines launched this year. Sales and "
        "Support grew modestly in line with customer growth.",
        styles["Normal"],
    ))

    doc.build(story)
    print(f"Sample PDF written to {PDF_PATH}")


if __name__ == "__main__":
    make_pdf()
