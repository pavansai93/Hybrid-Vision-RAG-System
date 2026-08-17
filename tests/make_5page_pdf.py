"""
Generates a 5-page sample PDF with multiple charts/tables spread across
pages — lighter than a 20+ page real document, but still gives CLIP and
the vision captioning pipeline real varied visual content to work with
(unlike the 1-page sample, which only had one chart and one table).

Run: python tests/make_5page_pdf.py
Output: tests/five_pages.pdf
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from pathlib import Path

OUT_DIR = Path(__file__).parent
PDF_PATH = OUT_DIR / "five_pages.pdf"


def make_chart(kind: str, filename: str):
    path = OUT_DIR / filename
    plt.figure(figsize=(5, 3))

    if kind == "bar":
        quarters = ["Q1", "Q2", "Q3", "Q4"]
        revenue = [120, 150, 135, 180]
        plt.bar(quarters, revenue, color="#4C72B0")
        plt.title("Quarterly Revenue (in $1000s)")
        plt.ylabel("Revenue")

    elif kind == "line":
        months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun"]
        users = [1200, 1450, 1600, 1550, 1800, 2100]
        plt.plot(months, users, marker="o", color="#DD8452")
        plt.title("Monthly Active Users")
        plt.ylabel("Users")

    elif kind == "pie":
        labels = ["Engineering", "Sales", "Marketing", "Support"]
        sizes = [45, 25, 15, 15]
        plt.pie(sizes, labels=labels, autopct="%1.0f%%", colors=["#4C72B0", "#DD8452", "#55A868", "#C44E52"])
        plt.title("Headcount by Department")

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def make_pdf():
    doc = SimpleDocTemplate(str(PDF_PATH), pagesize=letter)
    styles = getSampleStyleSheet()
    story = []

    # --- Page 1: Title + intro text ---
    story.append(Paragraph("Quarterly Business Report — 5 Page Test Document", styles["Title"]))
    story.append(Spacer(1, 12))
    story.append(Paragraph(
        "This is a lightweight multi-page test document, generated to test "
        "the vision RAG pipeline with several different chart types spread "
        "across multiple pages — a bar chart, a line chart, and a pie chart "
        "— alongside a couple of data tables. Smaller than a real 20+ page "
        "document, but with enough varied visual content to be a meaningful "
        "test beyond a single one-page sample.",
        styles["Normal"],
    ))
    story.append(PageBreak())

    # --- Page 2: Bar chart + table ---
    story.append(Paragraph("Revenue Overview", styles["Heading1"]))
    story.append(Spacer(1, 12))
    bar_path = make_chart("bar", "_chart_bar.png")
    story.append(Image(str(bar_path), width=350, height=210))
    story.append(Spacer(1, 20))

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
    story.append(Paragraph("Department Headcount", styles["Heading2"]))
    story.append(t)
    story.append(PageBreak())

    # --- Page 3: Line chart ---
    story.append(Paragraph("User Growth", styles["Heading1"]))
    story.append(Spacer(1, 12))
    story.append(Paragraph(
        "Monthly active users grew steadily through the first half of the "
        "year, with a small dip in April before recovering strongly in May "
        "and June.",
        styles["Normal"],
    ))
    story.append(Spacer(1, 12))
    line_path = make_chart("line", "_chart_line.png")
    story.append(Image(str(line_path), width=350, height=210))
    story.append(PageBreak())

    # --- Page 4: Pie chart + second table ---
    story.append(Paragraph("Team Composition", styles["Heading1"]))
    story.append(Spacer(1, 12))
    pie_path = make_chart("pie", "_chart_pie.png")
    story.append(Image(str(pie_path), width=350, height=260))
    story.append(Spacer(1, 20))

    table2_data = [
        ["Metric", "Value"],
        ["Total Employees", "42"],
        ["Avg Tenure (years)", "2.3"],
        ["Open Roles", "6"],
    ]
    t2 = Table(table2_data, colWidths=[150, 100])
    t2.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#55A868")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
    ]))
    story.append(Paragraph("Team Metrics", styles["Heading2"]))
    story.append(t2)
    story.append(PageBreak())

    # --- Page 5: Closing text ---
    story.append(Paragraph("Summary", styles["Heading1"]))
    story.append(Spacer(1, 12))
    story.append(Paragraph(
        "Overall, the quarter showed strong growth across revenue, user "
        "engagement, and team headcount. Engineering remains the largest "
        "department, reflecting continued investment in product development. "
        "The team plans to fill six open roles in the coming quarter, "
        "focused primarily on engineering and sales.",
        styles["Normal"],
    ))

    doc.build(story)
    print(f"5-page PDF written to {PDF_PATH}")


if __name__ == "__main__":
    make_pdf()