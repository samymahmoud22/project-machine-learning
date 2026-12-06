"""
=============================================================================
Academic & Business Project Report Generator (.docx)
Course: Machine Learning 2026 — Assoc. Prof. Mohamed Abd Elfattah (MET CS)
Includes Full 8 Diagrams, Multi-Metric Benchmarks, Economic ROI & Stakeholders
=============================================================================
"""

import os
import sys
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)
from ml_engine import IrisMLEngine


def set_cell_background(cell, hex_color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    tcPr.append(shd)


def add_figure(doc, img_path, caption_text, width_in=6.0):
    if os.path.exists(img_path):
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.add_run().add_picture(img_path, width=Inches(width_in))
        p_cap = doc.add_paragraph(caption_text)
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_cap.runs[0].font.size = Pt(9.5)
        p_cap.runs[0].font.italic = True


def create_report():
    print("Generating comprehensive academic & economic Word report...")
    engine = IrisMLEngine()
    viz_dir = os.path.join(BASE_DIR, "visualizations")
    if not os.path.exists(os.path.join(viz_dir, "economic_roi_and_roc.png")):
        engine.generate_all_plots(viz_dir)

    doc = Document()
    for s in doc.sections:
        s.top_margin = Inches(0.9)
        s.bottom_margin = Inches(0.9)
        s.left_margin = Inches(0.9)
        s.right_margin = Inches(0.9)

    # Title Header
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_title = p_title.add_run("ACADEMIC & BUSINESS IMPACT PROJECT REPORT\n")
    r_title.font.size = Pt(21)
    r_title.font.bold = True
    r_title.font.color.rgb = RGBColor(31, 106, 165)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_sub = p_sub.add_run(
        "Course: Machine Learning 2026 | Computer Science Department (MET)\n"
        "Instructor: Assoc. Prof. Mohamed Abd Elfattah\n"
    )
    r_sub.font.size = Pt(11.5)
    r_sub.font.bold = True
    r_sub.font.color.rgb = RGBColor(90, 90, 90)

    p_proj = doc.add_paragraph()
    p_proj.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_proj = p_proj.add_run(
        "Automated Botanical Iris Classification, Multi-Model Benchmarking & AgriTech Economic ROI System\n"
    )
    r_proj.font.size = Pt(14)
    r_proj.font.bold = True
    r_proj.font.color.rgb = RGBColor(43, 138, 62)

    doc.add_paragraph("—" * 60)

    # 1. Executive Summary
    doc.add_heading("1. Executive Summary & Project Vision", level=1)
    doc.add_paragraph(
        "This project delivers an end-to-end supervised Machine Learning classification system accompanied by an "
        "interactive bilingual Desktop GUI and a quantitative Economic & Stakeholder ROI model. Using the benchmark "
        "UCI Iris morphological dataset (150 specimens across 3 botanical species), the system trains and compares "
        "five foundational classifiers: Random Forest, Decision Tree (Gini), K-Nearest Neighbors (KNN), Logistic "
        "Regression, and Gaussian Naïve Bayes."
    )

    # 2. Exploratory Data Analysis
    doc.add_heading("2. Dataset Exploration & Correlation Structure", level=1)
    doc.add_paragraph(
        "Each specimen is characterized by four continuous morphological dimensions (Sepal Length, Sepal Width, "
        "Petal Length, and Petal Width in cm) across three balanced classes (50 samples each: Iris Setosa, Iris "
        "Versicolor, and Iris Virginica). Petal Length and Petal Width exhibit a 0.96 Pearson correlation and "
        "provide near-linear separability for Setosa and strong discriminative boundaries between Versicolor and Virginica."
    )
    add_figure(doc, os.path.join(viz_dir, "feature_distributions.png"),
               "Figure 1: Morphological feature boxplots and specimen distributions across species.", 5.9)
    add_figure(doc, os.path.join(viz_dir, "correlation_heatmap.png"),
               "Figure 2: Annotated Pearson correlation matrix of morphological features.", 5.2)

    # 3. Theoretical Formulation & Decision Boundaries
    doc.add_heading("3. Decision Tree Architecture & 2D Decision Regions", level=1)
    doc.add_paragraph(
        "Following Lecture 4 & Lecture 5 principles, Decision Trees partition feature space by minimizing Gini Impurity "
        "Gini(D) = 1 - Σ(p_i)², while Random Forest aggregates 100 bootstrap trees to reduce variance. Below are the "
        "exact learned tree rules and 2D decision boundaries in petal space."
    )
    add_figure(doc, os.path.join(viz_dir, "decision_tree_architecture.png"),
               "Figure 3: Complete trained Decision Tree split hierarchy (max_depth=4).", 6.1)
    add_figure(doc, os.path.join(viz_dir, "decision_boundaries_2d.png"),
               "Figure 4: 2D classification decision boundaries (Decision Tree vs. Random Forest).", 6.1)

    # 4. Comprehensive Metrics Table
    doc.add_heading("4. Multi-Model Evaluation Metrics & Cross-Validation", level=1)
    table = doc.add_table(rows=1, cols=7)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    headers = ["Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "5-Fold CV"]
    hdr_cells = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr_cells[i].text = h
        hdr_cells[i].paragraphs[0].runs[0].font.bold = True
        hdr_cells[i].paragraphs[0].runs[0].font.size = Pt(9.5)
        set_cell_background(hdr_cells[i], "1F6AA5")
        hdr_cells[i].paragraphs[0].runs[0].font.color.rgb = RGBColor(255, 255, 255)

    for name, res in engine.evaluation_results.items():
        row = table.add_row().cells
        row[0].text = name
        row[1].text = f"{res['accuracy']*100:.2f}%"
        row[2].text = f"{res['precision']*100:.2f}%"
        row[3].text = f"{res['recall']*100:.2f}%"
        row[4].text = f"{res['f1_score']*100:.2f}%"
        row[5].text = f"{res['roc_auc']*100:.2f}%"
        row[6].text = f"{res['cv_mean']*100:.2f}% ±{res['cv_std']*100:.2f}%"
        for c in row:
            c.paragraphs[0].runs[0].font.size = Pt(9)

    doc.add_paragraph()
    add_figure(doc, os.path.join(viz_dir, "model_benchmarking.png"),
               "Figure 5: Comparative multi-metric bar chart across all five trained classifiers.", 6.0)
    add_figure(doc, os.path.join(viz_dir, "confusion_matrices.png"),
               "Figure 6: Holdout test set confusion matrices (N=30 stratified samples).", 6.1)
    add_figure(doc, os.path.join(viz_dir, "feature_importance.png"),
               "Figure 7: Feature importance comparison confirming Petal dominance (>95%).", 5.5)

    # 5. Economic, Investment & Stakeholder Analysis
    doc.add_heading("5. Economic Dimension, Investment ROI & Stakeholders", level=1)
    econ = engine.calculate_economic_impact(annual_samples=50000)
    doc.add_paragraph(
        "Beyond academic metrics, automated morphological classification directly addresses quality-control bottlenecks "
        "in commercial nurseries, botanical seed banks, and pharmaceutical/essential-oil extraction lines:\n"
        f"• Annual Sorting Volume Simulated: {econ['annual_samples']:,} specimens/year\n"
        f"• Traditional Manual Sorting + Human Error Cost (14% misgrading): ${econ['total_manual_cost_usd']:,.2f}/year\n"
        f"• Automated ML Grading + Residual Error Cost (3.33%): ${econ['total_ai_cost_usd']:,.2f}/year\n"
        f"• Net Annual Operational Savings: ${econ['annual_savings_usd']:,.2f}/year ({econ['cost_reduction_pct']}% cost reduction)\n"
        f"• Estimated Deployment Investment (CAPEX): ${econ['system_investment_usd']:,.2f}\n"
        f"• First-Year Return on Investment (ROI): {econ['roi_percent']:,.1f}% (Payback Period: {econ['payback_months']:.2f} months)\n\n"
        "Key Stakeholders:\n"
        "1. Agribusiness Investors & Nursery Owners: Maximize profit margins and achieve rapid capital payback (< 1 month).\n"
        "2. Pharmaceutical & Cosmetic Supply Chains: Guarantee botanical raw material purity and prevent batch contamination.\n"
        "3. Quality-Control Agronomists: Utilize a zero-code bilingual GUI with instant consensus across 5 AI models.\n"
        "4. Academic & R&D Institutions: Bridge theoretical supervised learning with measurable industrial KPIs."
    )
    add_figure(doc, os.path.join(viz_dir, "economic_roi_and_roc.png"),
               "Figure 8: Multi-class ROC-AUC curves alongside annual Economic Cost & ROI simulation.", 6.1)

    out_file = os.path.join(BASE_DIR, "ML_Project_Report.docx")
    doc.save(out_file)
    print(f"Report saved successfully to: {out_file}")
    return out_file


def build_academic_report():
    return create_report()


if __name__ == "__main__":
    create_report()
