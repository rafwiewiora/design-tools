#!/usr/bin/env python
"""
Generate summary reports and PowerPoint slides for MMP-ADME database.
"""

import os
import json
import logging
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

PROJECT_DIR = Path(__file__).parent.parent
MMP_DIR = PROJECT_DIR / "data" / "mmp_databases"
ANALYSIS_DIR = PROJECT_DIR / "analysis"
REPORTS_DIR = PROJECT_DIR / "reports"
SLIDES_DIR = PROJECT_DIR / "slides"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
SLIDES_DIR.mkdir(parents=True, exist_ok=True)


def generate_text_report():
    """Generate a comprehensive text report."""
    logger.info("Generating text report...")

    report_lines = []
    report_lines.append("=" * 80)
    report_lines.append("MATCHED MOLECULAR PAIRS DATABASE FOR ADME OPTIMIZATION")
    report_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    report_lines.append("=" * 80)
    report_lines.append("")

    # Overview
    report_lines.append("1. OVERVIEW")
    report_lines.append("-" * 40)
    report_lines.append("")
    report_lines.append("This database contains matched molecular pairs (MMPs) extracted from")
    report_lines.append("public ADME datasets, organized by key endpoints:")
    report_lines.append("")
    report_lines.append("  * CYP3A4 Inhibition - IC50/pIC50 and binary from ChEMBL, TDC/Veith, BindingDB")
    report_lines.append("  * CYP Panel - CYP1A2, CYP2C9, CYP2C19, CYP2D6 binary/IC50 from TDC + ChEMBL")
    report_lines.append("  * Microsomal Stability - CLint, t1/2, HLM/RLM binary from 58K+ molecules")
    report_lines.append("  * Hepatocyte Stability - CLint, t1/2 from 8K+ molecules")
    report_lines.append("")

    # Data sources
    report_lines.append("2. DATA SOURCES")
    report_lines.append("-" * 40)
    report_lines.append("")
    report_lines.append("  a) ChEMBL Database (www.ebi.ac.uk/chembl)")
    report_lines.append("     - CYP3A4 target (CHEMBL340): IC50, Ki binding/functional data")
    report_lines.append("     - CYP Panel: CYP2C9, CYP2C19, CYP2D6 IC50/Ki data")
    report_lines.append("     - Microsomal stability assays: CLint, t1/2, stability % (135K+ records)")
    report_lines.append("     - Hepatocyte stability assays: CLint, t1/2 (15K+ records)")
    report_lines.append("")
    report_lines.append("  b) Therapeutics Data Commons (TDC)")
    report_lines.append("     - CYP3A4 Veith: Binary inhibition (12K compounds)")
    report_lines.append("     - CYP1A2 Veith: Binary inhibition (12K compounds)")
    report_lines.append("     - CYP2C9 Veith: Binary inhibition (12K compounds)")
    report_lines.append("     - CYP2C19 Veith: Binary inhibition (12K compounds)")
    report_lines.append("     - CYP2D6 Veith: Binary inhibition (13K compounds)")
    report_lines.append("     - AstraZeneca microsomal clearance dataset")
    report_lines.append("     - AstraZeneca hepatocyte clearance dataset")
    report_lines.append("     - Obach half-life dataset, HLM/RLM binary datasets")
    report_lines.append("")
    report_lines.append("  c) BindingDB")
    report_lines.append("     - CYP3A4 IC50/Ki binding data")
    report_lines.append("")
    report_lines.append("  d) PubChem BioAssay")
    report_lines.append("     - Tox21 CYP3A4 qHTS (AID 1851)")
    report_lines.append("     - NCATS CYP3A4 assays")
    report_lines.append("")

    # Database statistics
    report_lines.append("3. DATABASE STATISTICS")
    report_lines.append("-" * 40)
    report_lines.append("")

    overview_file = ANALYSIS_DIR / "overview_stats.csv"
    if overview_file.exists():
        stats_df = pd.read_csv(overview_file)
        for _, row in stats_df.iterrows():
            report_lines.append(f"  {row['Endpoint']}:")
            report_lines.append(f"    Total Pairs:            {int(row['Total Pairs']):>10,}")
            report_lines.append(f"    Unique Molecules:       {int(row['Unique Molecules']):>10,}")
            report_lines.append(f"    Unique Transforms:      {int(row['Unique Transforms']):>10,}")
            report_lines.append(f"    High-confidence (>=5):  {int(row.get('Transforms (>=5 pairs)', 0)):>10,}")
            report_lines.append(f"    Very reliable (>=10):   {int(row.get('Transforms (>=10 pairs)', 0)):>10,}")
            report_lines.append("")

    # Key findings per endpoint
    report_lines.append("4. KEY TRANSFORMATIONS BY ENDPOINT")
    report_lines.append("-" * 40)
    report_lines.append("")

    endpoints = {
        'cyp3a4_pic50': {
            'title': 'CYP3A4 Inhibition (pIC50)',
            'interpretation': 'Positive delta = increased inhibition (less desirable for most programs)',
            'goal': 'REDUCE pIC50 (negative delta) to decrease CYP3A4 inhibition liability',
        },
        'cyp3a4_binary': {
            'title': 'CYP3A4 Inhibition (Binary)',
            'interpretation': 'Positive delta = higher probability of being an inhibitor',
            'goal': 'REDUCE inhibition probability (negative delta) to decrease CYP3A4 liability',
        },
        'microsomal_clint': {
            'title': 'Microsomal Stability (log CLint)',
            'interpretation': 'Positive delta = increased clearance (less stable)',
            'goal': 'REDUCE log CLint (negative delta) to improve metabolic stability',
        },
        'microsomal_human_binary': {
            'title': 'HLM Stability (Binary)',
            'interpretation': 'Positive delta = higher probability of being metabolized',
            'goal': 'REDUCE probability (negative delta) to improve metabolic stability',
        },
        'hepatocyte_clint': {
            'title': 'Hepatocyte Stability (log CLint)',
            'interpretation': 'Positive delta = increased clearance (less stable)',
            'goal': 'REDUCE log CLint (negative delta) to improve metabolic stability',
        },
        'cyp1a2_binary': {
            'title': 'CYP1A2 Inhibition (Binary)',
            'interpretation': 'Positive delta = higher probability of being an inhibitor',
            'goal': 'REDUCE inhibition probability (negative delta) to decrease CYP1A2 liability',
        },
        'cyp2c9_binary': {
            'title': 'CYP2C9 Inhibition (Binary)',
            'interpretation': 'Positive delta = higher probability of being an inhibitor',
            'goal': 'REDUCE inhibition probability (negative delta) to decrease CYP2C9 liability',
        },
        'cyp2c9_pic50': {
            'title': 'CYP2C9 Inhibition (pIC50)',
            'interpretation': 'Positive delta = increased inhibition potency',
            'goal': 'REDUCE pIC50 (negative delta) to decrease CYP2C9 inhibition',
        },
        'cyp2c19_binary': {
            'title': 'CYP2C19 Inhibition (Binary)',
            'interpretation': 'Positive delta = higher probability of being an inhibitor',
            'goal': 'REDUCE inhibition probability (negative delta) to decrease CYP2C19 liability',
        },
        'cyp2d6_binary': {
            'title': 'CYP2D6 Inhibition (Binary)',
            'interpretation': 'Positive delta = higher probability of being an inhibitor',
            'goal': 'REDUCE inhibition probability (negative delta) to decrease CYP2D6 liability',
        },
    }

    for key, info in endpoints.items():
        summary_file = ANALYSIS_DIR / f"{key}_summary_table.csv"
        if summary_file.exists():
            report_lines.append(f"  {info['title']}")
            report_lines.append(f"  Interpretation: {info['interpretation']}")
            report_lines.append(f"  Design goal: {info['goal']}")
            report_lines.append("")

            summary = pd.read_csv(summary_file)

            # Beneficial transforms (for CYP3A4, negative delta = less inhibition)
            if 'cyp' in key:
                beneficial = summary[summary['Mean Delta'] < 0].head(10)
                detrimental = summary[summary['Mean Delta'] > 0].head(10)
            else:
                # For stability, negative log CLint = lower clearance = more stable
                beneficial = summary[summary['Mean Delta'] < 0].head(10)
                detrimental = summary[summary['Mean Delta'] > 0].head(10)

            if len(beneficial) > 0:
                report_lines.append("  BENEFICIAL Transformations (improve property):")
                for _, row in beneficial.iterrows():
                    report_lines.append(
                        f"    {row['Transformation']:<50s} "
                        f"delta={row['Mean Delta']:>+7.3f}  "
                        f"n={int(row['Pairs']):>4d}"
                    )
                report_lines.append("")

            if len(detrimental) > 0:
                report_lines.append("  DETRIMENTAL Transformations (worsen property):")
                for _, row in detrimental.iterrows():
                    report_lines.append(
                        f"    {row['Transformation']:<50s} "
                        f"delta={row['Mean Delta']:>+7.3f}  "
                        f"n={int(row['Pairs']):>4d}"
                    )
                report_lines.append("")

            report_lines.append("")

    # Cross-endpoint analysis
    report_lines.append("5. CROSS-ENDPOINT ANALYSIS")
    report_lines.append("-" * 40)
    report_lines.append("")

    cross_file = ANALYSIS_DIR / "cross_endpoint_transforms.csv"
    if cross_file.exists():
        cross_df = pd.read_csv(cross_file)
        report_lines.append(f"  Found {len(cross_df)} transformations appearing in >= 2 ADME endpoints")
        report_lines.append("")

        # Show top cross-endpoint transforms
        if len(cross_df) > 0:
            report_lines.append("  Top cross-endpoint transformations:")
            for _, row in cross_df.head(15).iterrows():
                report_lines.append(f"    {row['transform']}")
                delta_cols = [c for c in cross_df.columns if '_delta' in c]
                for dc in delta_cols:
                    if pd.notna(row.get(dc)):
                        endpoint = dc.replace('_delta', '')
                        pairs_col = dc.replace('_delta', '_pairs')
                        n = int(row.get(pairs_col, 0)) if pd.notna(row.get(pairs_col)) else 0
                        report_lines.append(f"      {endpoint}: delta = {row[dc]:+.3f} (n={n})")
                report_lines.append("")
    else:
        report_lines.append("  Cross-endpoint analysis not available (insufficient data)")
        report_lines.append("")

    # Methodology
    report_lines.append("6. METHODOLOGY")
    report_lines.append("-" * 40)
    report_lines.append("")
    report_lines.append("  MMP Identification:")
    report_lines.append("    - Single-cut fragmentation using RDKit rdMMPA")
    report_lines.append("    - Molecules standardized: salt removal, largest fragment, canonical SMILES")
    report_lines.append("    - MW filter: 100-900 Da, >= 6 heavy atoms")
    report_lines.append("    - Property values aggregated per molecule (median)")
    report_lines.append("")
    report_lines.append("  Property Values:")
    report_lines.append("    - CYP3A4: pIC50 = -log10(IC50 in M)")
    report_lines.append("    - Microsomal CLint: log10(CLint in uL/min/mg protein)")
    report_lines.append("    - Hepatocyte CLint: log10(CLint in uL/min/million cells)")
    report_lines.append("")
    report_lines.append("  Transform Statistics:")
    report_lines.append("    - Delta = property(mol2) - property(mol1)")
    report_lines.append("    - Minimum 3 pairs required for reporting")
    report_lines.append("    - Transforms with >= 5 pairs considered high-confidence")
    report_lines.append("")

    # Files
    report_lines.append("7. OUTPUT FILES")
    report_lines.append("-" * 40)
    report_lines.append("")
    report_lines.append("  Data:")
    for f in sorted(MMP_DIR.glob("*")):
        report_lines.append(f"    data/mmp_databases/{f.name}")
    report_lines.append("")
    report_lines.append("  Analysis:")
    for f in sorted(ANALYSIS_DIR.glob("*")):
        report_lines.append(f"    analysis/{f.name}")
    report_lines.append("")

    # Write report
    report_text = "\n".join(report_lines)
    report_file = REPORTS_DIR / "mmp_adme_report.txt"
    with open(report_file, 'w') as f:
        f.write(report_text)
    logger.info(f"Saved text report: {report_file}")

    return report_text


def generate_slides():
    """Generate PowerPoint slides summarizing the MMP-ADME database."""
    logger.info("Generating PowerPoint slides...")

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # --- Title Slide ---
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank
    # Title
    txBox = slide.shapes.add_textbox(Inches(1), Inches(2), Inches(11), Inches(2))
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Matched Molecular Pairs Database\nfor ADME Property Optimization"
    p.font.size = Pt(36)
    p.font.bold = True
    p.font.color.rgb = RGBColor(0x1B, 0x3A, 0x5C)
    p.alignment = PP_ALIGN.CENTER

    # Subtitle
    txBox2 = slide.shapes.add_textbox(Inches(2), Inches(4.5), Inches(9), Inches(1.5))
    tf2 = txBox2.text_frame
    tf2.word_wrap = True
    p2 = tf2.paragraphs[0]
    p2.text = "CYP3A4 Inhibition | Microsomal Stability | Hepatocyte Stability"
    p2.font.size = Pt(20)
    p2.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
    p2.alignment = PP_ALIGN.CENTER

    p3 = tf2.add_paragraph()
    p3.text = f"Generated: {datetime.now().strftime('%Y-%m-%d')}"
    p3.font.size = Pt(14)
    p3.font.color.rgb = RGBColor(0x88, 0x88, 0x88)
    p3.alignment = PP_ALIGN.CENTER

    # --- Data Sources Slide ---
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_slide_title(slide, "Data Sources")

    sources_text = [
        ("ChEMBL", "CYP3A4 IC50/Ki (CHEMBL340), microsomal & hepatocyte stability assays"),
        ("TDC", "CYP3A4 Veith (12k compounds), AZ microsomal/hepatocyte clearance, Obach t1/2"),
        ("PubChem", "Tox21 CYP3A4 qHTS (AID 1851), NCATS CYP3A4 assays"),
    ]

    y_pos = 1.8
    for source, desc in sources_text:
        txBox = slide.shapes.add_textbox(Inches(1.5), Inches(y_pos), Inches(10), Inches(0.8))
        tf = txBox.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        run = p.add_run()
        run.text = f"{source}: "
        run.font.size = Pt(18)
        run.font.bold = True
        run.font.color.rgb = RGBColor(0x1B, 0x3A, 0x5C)
        run2 = p.add_run()
        run2.text = desc
        run2.font.size = Pt(16)
        run2.font.color.rgb = RGBColor(0x33, 0x33, 0x33)
        y_pos += 1.2

    # --- Overview Stats Slide ---
    overview_file = ANALYSIS_DIR / "overview_stats.csv"
    if overview_file.exists():
        stats_df = pd.read_csv(overview_file)

        slide = prs.slides.add_slide(prs.slide_layouts[6])
        add_slide_title(slide, "Database Overview")

        # Add table
        rows = len(stats_df) + 1
        cols = 5
        table_shape = slide.shapes.add_table(
            rows, cols, Inches(1), Inches(1.8), Inches(11), Inches(rows * 0.6)
        )
        table = table_shape.table

        # Headers
        headers = ['Endpoint', 'Pairs', 'Molecules', 'Transforms', 'High-conf (>=5)']
        for i, h in enumerate(headers):
            cell = table.cell(0, i)
            cell.text = h
            for paragraph in cell.text_frame.paragraphs:
                paragraph.font.size = Pt(14)
                paragraph.font.bold = True
                paragraph.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(0x1B, 0x3A, 0x5C)

        # Data rows
        for row_idx, (_, row) in enumerate(stats_df.iterrows(), 1):
            data = [
                row['Endpoint'],
                f"{int(row['Total Pairs']):,}",
                f"{int(row['Unique Molecules']):,}",
                f"{int(row['Unique Transforms']):,}",
                f"{int(row.get('Transforms (>=5 pairs)', 0)):,}",
            ]
            for col_idx, val in enumerate(data):
                cell = table.cell(row_idx, col_idx)
                cell.text = str(val)
                for paragraph in cell.text_frame.paragraphs:
                    paragraph.font.size = Pt(12)

    # --- Per-endpoint slides with charts ---
    endpoint_configs = [
        ('cyp3a4_pic50', 'CYP3A4 Inhibition (pIC50)',
         'Goal: REDUCE pIC50 to decrease CYP3A4 inhibition liability'),
        ('cyp3a4_binary', 'CYP3A4 Inhibition (Binary)',
         'Goal: REDUCE inhibition probability to decrease CYP3A4 liability'),
        ('microsomal_clint', 'Microsomal Stability (log CLint)',
         'Goal: REDUCE log CLint to improve metabolic stability'),
        ('microsomal_human_binary', 'HLM Stability (Binary)',
         'Goal: REDUCE metabolized probability to improve HLM stability'),
        ('hepatocyte_clint', 'Hepatocyte Stability (log CLint)',
         'Goal: REDUCE log CLint to improve hepatocyte stability'),
    ]

    for name, title, goal in endpoint_configs:
        # Check if we have charts
        chart_files = [
            ANALYSIS_DIR / f"{name}_top_transforms.png",
            ANALYSIS_DIR / f"{name}_impactful_transforms.png",
            ANALYSIS_DIR / f"{name}_delta_distribution.png",
        ]

        existing_charts = [f for f in chart_files if f.exists()]

        if existing_charts:
            slide = prs.slides.add_slide(prs.slide_layouts[6])
            add_slide_title(slide, title)

            # Add goal text
            txBox = slide.shapes.add_textbox(Inches(1), Inches(1.3), Inches(11), Inches(0.5))
            tf = txBox.text_frame
            p = tf.paragraphs[0]
            p.text = goal
            p.font.size = Pt(14)
            p.font.italic = True
            p.font.color.rgb = RGBColor(0x55, 0x55, 0x55)

            # Add charts
            for i, chart_file in enumerate(existing_charts):
                if i == 0:
                    # Main chart large
                    try:
                        slide.shapes.add_picture(
                            str(chart_file), Inches(0.5), Inches(2),
                            width=Inches(12), height=Inches(5)
                        )
                    except Exception as e:
                        logger.warning(f"  Error adding chart {chart_file}: {e}")
                elif i >= 1:
                    # Additional charts on separate slide
                    slide2 = prs.slides.add_slide(prs.slide_layouts[6])
                    add_slide_title(slide2, f"{title} - Analysis")
                    try:
                        slide2.shapes.add_picture(
                            str(chart_file), Inches(0.5), Inches(1.5),
                            width=Inches(12), height=Inches(5.5)
                        )
                    except Exception as e:
                        logger.warning(f"  Error adding chart {chart_file}: {e}")

        # Summary table slide
        summary_file = ANALYSIS_DIR / f"{name}_summary_table.csv"
        if summary_file.exists():
            summary = pd.read_csv(summary_file)
            if len(summary) > 0:
                slide = prs.slides.add_slide(prs.slide_layouts[6])
                add_slide_title(slide, f"{title} - Key Transformations")

                # Show top 10 transforms
                top = summary.head(10)
                rows = len(top) + 1
                cols = 5
                table_shape = slide.shapes.add_table(
                    rows, cols, Inches(0.5), Inches(1.8), Inches(12), Inches(rows * 0.5)
                )
                table = table_shape.table

                headers = ['Transformation', 'Pairs', 'Mean Delta', 'Std Delta', 'Direction']
                for i, h in enumerate(headers):
                    cell = table.cell(0, i)
                    cell.text = h
                    for paragraph in cell.text_frame.paragraphs:
                        paragraph.font.size = Pt(12)
                        paragraph.font.bold = True
                        paragraph.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
                    cell.fill.solid()
                    cell.fill.fore_color.rgb = RGBColor(0x1B, 0x3A, 0x5C)

                for row_idx, (_, row) in enumerate(top.iterrows(), 1):
                    data = [
                        str(row['Transformation'])[:50],
                        str(int(row['Pairs'])),
                        f"{row['Mean Delta']:+.3f}",
                        f"{row['Std Delta']:.3f}" if pd.notna(row['Std Delta']) else "N/A",
                        str(row['Direction']),
                    ]
                    for col_idx, val in enumerate(data):
                        cell = table.cell(row_idx, col_idx)
                        cell.text = val
                        for paragraph in cell.text_frame.paragraphs:
                            paragraph.font.size = Pt(10)
                            if col_idx == 0:
                                paragraph.font.name = 'Courier New'

    # --- Cross-endpoint slide ---
    cross_chart = ANALYSIS_DIR / "cross_endpoint_heatmap.png"
    if cross_chart.exists():
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        add_slide_title(slide, "Cross-Endpoint Transform Effects")
        try:
            slide.shapes.add_picture(
                str(cross_chart), Inches(0.5), Inches(1.5),
                width=Inches(12), height=Inches(5.5)
            )
        except Exception as e:
            logger.warning(f"  Error adding cross-endpoint chart: {e}")

    # --- Methodology Slide ---
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_slide_title(slide, "Methodology")

    methods = [
        "MMP fragmentation: RDKit rdMMPA (single-cut) + mmpdb",
        "SMILES standardization: Salt removal, largest fragment, canonical form",
        "MW filter: 100-900 Da, >= 6 heavy atoms",
        "Property aggregation: Median per unique molecule",
        "CYP3A4: pIC50 = -log10(IC50 in M) from ChEMBL + TDC",
        "Clearance: log10-transformed CLint values",
        "Minimum 3 pairs for transform reporting, >= 5 for high confidence",
    ]

    txBox = slide.shapes.add_textbox(Inches(1.5), Inches(1.8), Inches(10), Inches(5))
    tf = txBox.text_frame
    tf.word_wrap = True

    for m in methods:
        p = tf.add_paragraph()
        p.text = f"  {m}"
        p.font.size = Pt(16)
        p.space_after = Pt(8)
        p.font.color.rgb = RGBColor(0x33, 0x33, 0x33)

    # Save
    output_file = SLIDES_DIR / "mmp_adme_summary.pptx"
    prs.save(str(output_file))
    logger.info(f"Saved slides: {output_file}")


def add_slide_title(slide, title_text):
    """Add a styled title to a slide."""
    txBox = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(12), Inches(1))
    tf = txBox.text_frame
    p = tf.paragraphs[0]
    p.text = title_text
    p.font.size = Pt(28)
    p.font.bold = True
    p.font.color.rgb = RGBColor(0x1B, 0x3A, 0x5C)

    # Add line under title
    from pptx.util import Inches as In
    line = slide.shapes.add_connector(1, In(0.5), In(1.2), In(12.5), In(1.2))
    line.line.color.rgb = RGBColor(0x1B, 0x3A, 0x5C)
    line.line.width = Pt(2)


def main():
    logger.info("Generating reports and slides")

    report = generate_text_report()
    generate_slides()

    logger.info("\nReport generation complete!")
    logger.info(f"  Text report: {REPORTS_DIR / 'mmp_adme_report.txt'}")
    logger.info(f"  Slides: {SLIDES_DIR / 'mmp_adme_summary.pptx'}")


if __name__ == '__main__':
    main()
