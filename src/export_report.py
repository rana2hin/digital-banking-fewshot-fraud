"""Sync Kaggle outputs (including figures/) and compile a single full notebook PDF report."""

from __future__ import annotations

import argparse
import html
import io
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

FIGURE_ORDER = [
    ("Figure 1: Few-Shot Interception & Attribution Curves", "fig1_fewshot_curves.png"),
    ("Figure 2: 72-Hour Fraud Value Intercepted Across Waves", "fig2_72h_value_intercepted.png"),
    ("Figure 3: Confusion Matrices (k=0 Open-Set vs. k=20 Onboarded)", "fig3_confusion_k0_vs_k20.png"),
    ("Figure 4: Open-Set Normalized Entropy Separation (k=0)", "fig4_openset_entropy_dist.png"),
    ("Figure 5: 180-Day Multi-Channel Ledger & Emerging Wave Timeline", "fig5_ledger_wave_timeline.png"),
    ("Figure 6: Low-FPR Operating-Point ROC (0%-2% FPR) & PR Curves", "fig6_low_fpr_roc_pr.png"),
    ("Figure 7: Architecture Ablation & Known-Attack Retention", "fig7_ablation_and_retention.png"),
    ("Figure 8: T4 GPU Speed-Accuracy Pareto Frontier", "fig8_latency_pareto.png"),
]

TABLE_ORDER = [
    ("Table 1: Binary Interception & 72h Value Intercepted", "table1_binary_72h.csv"),
    ("Table 2: Multi-Class Attack Attribution", "table2_multiclass_attribution.csv"),
    ("Table 3: Open-Set Discovery (k=0) & Known-Attack Retention", "table3_openset_retention.csv"),
    ("Table 4: Isolated Inference Latency & Tier-1 -> Tier-2 Throughput", "table4_latency_tier2.csv"),
    ("Paired Statistical Significance (TabPFN-3.5 vs. Strongest GBDT)", "statistical_significance.csv"),
]


def _ensure_reportlab() -> None:
    try:
        import reportlab  # noqa: F401
    except ImportError:
        print("[REPORT] Installing reportlab ...", flush=True)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "reportlab>=4.0"],
            check=True,
        )


def _register_unicode_fonts() -> tuple[str, str, str]:
    """Register matplotlib's bundled DejaVu fonts for full Unicode glyph coverage (η, Δ, ±, →)."""
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    reg_name, bold_name, mono_name = "Helvetica", "Helvetica-Bold", "Courier"
    try:
        import matplotlib

        font_dir = Path(matplotlib.__file__).resolve().parent / "mpl-data" / "fonts" / "ttf"
        candidates = [
            ("DejaVuSans", font_dir / "DejaVuSans.ttf"),
            ("DejaVuSans-Bold", font_dir / "DejaVuSans-Bold.ttf"),
            ("DejaVuSans-Oblique", font_dir / "DejaVuSans-Oblique.ttf"),
            ("DejaVuSans-BoldOblique", font_dir / "DejaVuSans-BoldOblique.ttf"),
            ("DejaVuSansMono", font_dir / "DejaVuSansMono.ttf"),
        ]
        loaded: dict[str, bool] = {}
        for name, path in candidates:
            if path.exists():
                pdfmetrics.registerFont(TTFont(name, str(path)))
                loaded[name] = True
        if loaded.get("DejaVuSans"):
            reg_name = "DejaVuSans"
        if loaded.get("DejaVuSans-Bold"):
            bold_name = "DejaVuSans-Bold"
        if loaded.get("DejaVuSansMono"):
            mono_name = "DejaVuSansMono"
        if reg_name == "DejaVuSans" and bold_name == "DejaVuSans-Bold":
            italic_name = "DejaVuSans-Oblique" if loaded.get("DejaVuSans-Oblique") else "DejaVuSans"
            bold_italic_name = "DejaVuSans-BoldOblique" if loaded.get("DejaVuSans-BoldOblique") else "DejaVuSans-Bold"
            pdfmetrics.registerFontFamily(
                "DejaVuSans",
                normal="DejaVuSans",
                bold="DejaVuSans-Bold",
                italic=italic_name,
                boldItalic=bold_italic_name,
            )
    except Exception as exc:
        print(f"[WARN] Could not register DejaVu fonts ({exc}); using base PDF fonts.", flush=True)
    return reg_name, bold_name, mono_name


def _render_inline_math(expr: str) -> str:
    """Convert lightweight LaTeX math snippets in notebook markdown to Unicode."""
    replacements = [
        (r"\{", "{"),
        (r"\}", "}"),
        (r"\in", "∈"),
        (r"\Delta", "Δ"),
        (r"\eta", "η"),
        (r"\pm", "±"),
        (r"\rightarrow", "→"),
        (r"\to", "→"),
        (r"\times", "×"),
        (r"\le", "≤"),
        (r"\ge", "≥"),
    ]
    out = expr
    for src, dst in replacements:
        out = out.replace(src, dst)
    return out


def _md_inline(text: str, mono_font: str = "DejaVuSansMono") -> str:
    """Convert basic inline markdown (**bold**, *italic*, `code`, simple $math$) to safe ReportLab markup."""
    code_spans: list[str] = []

    def _stash_code(match: re.Match[str]) -> str:
        idx = len(code_spans)
        inner = html.escape(match.group(1))
        code_spans.append(f'<font name="{mono_font}" size="8.0" color="#1B4F72">{inner}</font>')
        return f"\x00CODE{idx}\x00"

    s = re.sub(r"`([^`]+)`", _stash_code, text)
    s = html.escape(s)
    s = re.sub(r"\$([^$]+)\$", lambda m: f"<i>{_render_inline_math(m.group(1))}</i>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<i>\1</i>", s)
    for idx, span in enumerate(code_spans):
        s = s.replace(f"\x00CODE{idx}\x00", span)
    return s


def _wrap_code_line(line: str, max_chars: int = 104) -> list[str]:
    if len(line) <= max_chars:
        return [line]
    parts: list[str] = []
    cur = line
    while len(cur) > max_chars:
        parts.append(cur[:max_chars])
        cur = "  " + cur[max_chars:]
    parts.append(cur)
    return parts


def _compress_image_for_pdf(img_path: Path, max_width_px: int = 1900) -> io.BytesIO:
    """Re-encode large PNGs slightly to keep the compiled PDF crisp yet GitHub-friendly."""
    from PIL import Image as PILImage

    buf = io.BytesIO()
    with PILImage.open(img_path) as im:
        rgb = im.convert("RGB")
        if rgb.width > max_width_px:
            ratio = max_width_px / float(rgb.width)
            rgb = rgb.resize((max_width_px, int(round(rgb.height * ratio))), PILImage.Resampling.LANCZOS)
        rgb.save(buf, format="JPEG", quality=88, optimize=True)
    buf.seek(0)
    return buf


def sync_outputs(outputs_dir: Path, sync_dir: Path) -> None:
    """Copy logs, summary, compact metrics CSVs, tables, and all figures into sync_dir."""
    sync_dir.mkdir(parents=True, exist_ok=True)

    run_log = outputs_dir / "run.log"
    if run_log.exists():
        shutil.copy2(run_log, sync_dir / "run.log")

    metrics_src = outputs_dir / "metrics"
    if metrics_src.exists():
        summary_p = metrics_src / "run_summary.json"
        if summary_p.exists():
            shutil.copy2(summary_p, sync_dir / "run_summary.json")
        metrics_dst = sync_dir / "metrics"
        metrics_dst.mkdir(parents=True, exist_ok=True)
        for fname in ("benchmark_runs.csv", "tier2_simulation.csv", "latency_results.csv"):
            src_f = metrics_src / fname
            if src_f.exists():
                shutil.copy2(src_f, metrics_dst / fname)

    for folder in ("tables", "figures"):
        src_d = outputs_dir / folder
        if src_d.exists():
            dst_d = sync_dir / folder
            if dst_d.exists():
                shutil.rmtree(dst_d)
            shutil.copytree(src_d, dst_d)


def build_pdf_report(
    notebook_path: Path,
    outputs_dir: Path,
    out_pdf: Path,
    run_mode: str | None = None,
) -> Path:
    """Compile notebook cells (markdown + code), run.log, tables, and figures into one PDF."""
    _ensure_reportlab()
    from PIL import Image as PILImage
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import (
        BaseDocTemplate,
        Frame,
        Image as RLImage,
        KeepTogether,
        NextPageTemplate,
        PageBreak,
        PageTemplate,
        Paragraph,
        Preformatted,
        Spacer,
        Table,
        TableStyle,
    )

    reg_font, bold_font, mono_font = _register_unicode_fonts()
    out_pdf.parent.mkdir(parents=True, exist_ok=True)

    p_w, p_h = A4
    l_w, l_h = landscape(A4)
    margin = 1.4 * cm

    def _draw_footer(canvas: Any, doc: Any) -> None:
        canvas.saveState()
        canvas.setFont(reg_font, 7.5)
        canvas.setFillColor(colors.HexColor("#666666"))
        canvas.drawString(margin, 0.75 * cm, "Digital Banking Few-Shot Fraud Benchmark — Executed Notebook & Results Report")
        canvas.drawRightString(doc.pagesize[0] - margin, 0.75 * cm, f"Page {doc.page}")
        canvas.restoreState()

    doc = BaseDocTemplate(str(out_pdf), pagesize=A4, leftMargin=margin, rightMargin=margin, topMargin=margin, bottomMargin=margin + 0.3 * cm)
    doc.addPageTemplates([
        PageTemplate(
            id="portrait",
            frames=[Frame(margin, margin + 0.3 * cm, p_w - 2 * margin, p_h - 2 * margin - 0.3 * cm, id="pf")],
            pagesize=A4,
            onPage=_draw_footer,
        ),
        PageTemplate(
            id="landscape",
            frames=[Frame(margin, margin + 0.3 * cm, l_w - 2 * margin, l_h - 2 * margin - 0.3 * cm, id="lf")],
            pagesize=landscape(A4),
            onPage=_draw_footer,
        ),
    ])

    accent = colors.HexColor("#1B4F72")
    subtle_bg = colors.HexColor("#F4F6F9")
    code_bg = colors.HexColor("#F7F8FA")
    border_c = colors.HexColor("#CBD5E1")

    title_s = ParagraphStyle("title", fontName=bold_font, fontSize=18, leading=23, textColor=accent, spaceAfter=8)
    subtitle_s = ParagraphStyle("subtitle", fontName=reg_font, fontSize=10, leading=14, textColor=colors.HexColor("#334155"), spaceAfter=12)
    h1_s = ParagraphStyle("h1", fontName=bold_font, fontSize=13, leading=17, textColor=accent, spaceBefore=12, spaceAfter=5, keepWithNext=True)
    h2_s = ParagraphStyle("h2", fontName=bold_font, fontSize=10.5, leading=14, textColor=colors.HexColor("#0F172A"), spaceBefore=9, spaceAfter=4, keepWithNext=True)
    body_s = ParagraphStyle("body", fontName=reg_font, fontSize=8.8, leading=12.5, textColor=colors.HexColor("#1E293B"), spaceAfter=4, alignment=TA_LEFT)
    bullet_s = ParagraphStyle("bullet", parent=body_s, leftIndent=12, firstLineIndent=-8, spaceAfter=2.5)
    code_label_s = ParagraphStyle("clabel", fontName=bold_font, fontSize=7.5, leading=10, textColor=colors.HexColor("#475569"), spaceBefore=6, spaceAfter=1.5, keepWithNext=True)
    code_s = ParagraphStyle("code", fontName=mono_font, fontSize=6.8, leading=8.8, textColor=colors.HexColor("#0F172A"))
    log_s = ParagraphStyle("log", fontName=mono_font, fontSize=6.3, leading=8.0, textColor=colors.HexColor("#0F172A"))
    tbl_hdr_s = ParagraphStyle("th", fontName=bold_font, fontSize=7.0, leading=8.6, textColor=colors.white)
    tbl_cell_s = ParagraphStyle("tc", fontName=reg_font, fontSize=6.8, leading=8.3, textColor=colors.HexColor("#0F172A"))
    caption_s = ParagraphStyle("cap", fontName=bold_font, fontSize=9.0, leading=11.5, textColor=accent, spaceBefore=5, spaceAfter=3, keepWithNext=True)
    note_s = ParagraphStyle("note", fontName=reg_font, fontSize=8.0, leading=11.0, textColor=colors.HexColor("#475569"), spaceAfter=6)

    story: list[Any] = []

    # 1. Cover / Run Summary
    summary_data: dict[str, Any] = {}
    summary_p = outputs_dir / "metrics" / "run_summary.json"
    if not summary_p.exists():
        summary_p = outputs_dir / "run_summary.json"
    if summary_p.exists():
        summary_data = json.loads(summary_p.read_text(encoding="utf-8"))

    story.append(Paragraph("Open-Set Few-Shot Detection &amp; Attribution of Emerging Digital Banking Threats", title_s))
    ts_now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    mode_lbl = run_mode or ("smoke" if summary_data.get("fast_smoke") else "full")
    story.append(
        Paragraph(
            f"Complete Notebook Source, Execution Log, Paper Tables &amp; Figures &nbsp;|&nbsp; "
            f"Generated {ts_now} &nbsp;|&nbsp; Mode: <b>{html.escape(str(mode_lbl))}</b>",
            subtitle_s,
        )
    )

    if summary_data:
        meta_rows = [[Paragraph("Parameter", tbl_hdr_s), Paragraph("Value", tbl_hdr_s)]]
        for key in (
            "project", "eval_mode", "fast_smoke", "run_signature", "tabpfn_max_ctx",
            "tabpfn_n_estimators", "tabpfn_fast_n_estimators", "gbdt_weight_power",
            "k_values", "seeds", "gpu_count", "parallel_workers", "total_runs",
            "elapsed_seconds", "data_path",
        ):
            if key in summary_data:
                meta_rows.append([
                    Paragraph(html.escape(key), tbl_cell_s),
                    Paragraph(html.escape(str(summary_data[key])), tbl_cell_s),
                ])
        meta_tbl = Table(meta_rows, colWidths=[5.2 * cm, p_w - 2 * margin - 5.2 * cm], repeatRows=1)
        meta_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), accent),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, subtle_bg]),
            ("GRID", (0, 0), (-1, -1), 0.4, border_c),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(meta_tbl)
        story.append(Spacer(1, 0.35 * cm))

    story.append(
        Paragraph(
            "Contents: (1) All Markdown &amp; Code Cells from <i>kaggle/run_kaggle.ipynb</i>, "
            "(2) Full Benchmark Execution Log (<i>run.log</i>), "
            "(3) All 4 Publication Tables &amp; Statistical Significance Tests, and "
            "(4) All 8 High-Resolution Figures (embedded on landscape pages).",
            note_s,
        )
    )
    story.append(Paragraph(
        "<i>Note:</i> Because Kaggle writes finalized <i>__notebook__.ipynb</i> outputs only after the last cell exits, "
        "this PDF is compiled live inside Step 7 from the repository notebook source, saved <i>run.log</i>, CSV tables, and PNG figures.",
        note_s,
    ))

    # 2. Notebook Cells (Markdown + Code)
    if notebook_path.exists():
        story.append(PageBreak())
        story.append(Paragraph("Section 1 — Notebook Source (Markdown &amp; Code Cells)", h1_s))
        nb = json.loads(notebook_path.read_text(encoding="utf-8"))
        code_idx = 0
        for cell in nb.get("cells", []):
            ctype = cell.get("cell_type")
            src_lines = "".join(cell.get("source", [])).splitlines()
            if ctype == "markdown":
                for raw in src_lines:
                    line = raw.strip()
                    if not line:
                        story.append(Spacer(1, 2))
                    elif line.startswith("### "):
                        story.append(Paragraph(_md_inline(line[4:], mono_font), h2_s))
                    elif line.startswith("## "):
                        story.append(Paragraph(_md_inline(line[3:], mono_font), h1_s))
                    elif line.startswith("# "):
                        story.append(Paragraph(_md_inline(line[2:], mono_font), h1_s))
                    elif line.startswith("> "):
                        story.append(Paragraph(_md_inline(line[2:], mono_font), note_s))
                    elif re.match(r"^[-*]\s+", line) or re.match(r"^\d+\.\s+", line):
                        story.append(Paragraph(f"• {_md_inline(re.sub(r'^([-*]|\d+\.)\s+', '', line), mono_font)}", bullet_s))
                    else:
                        story.append(Paragraph(_md_inline(line, mono_font), body_s))
            elif ctype == "code":
                code_idx += 1
                wrapped: list[str] = []
                for raw in src_lines:
                    wrapped.extend(_wrap_code_line(raw, max_chars=104))
                story.append(Paragraph(f"Code Cell [{code_idx}]", code_label_s))
                # Split very long code blocks across tables so ReportLab paginates cleanly
                chunk_size = 55
                for start in range(0, max(1, len(wrapped)), chunk_size):
                    chunk = "\n".join(wrapped[start : start + chunk_size]) or " "
                    c_tbl = Table([[Preformatted(chunk, code_s)]], colWidths=[p_w - 2 * margin])
                    c_tbl.setStyle(TableStyle([
                        ("BACKGROUND", (0, 0), (-1, -1), code_bg),
                        ("BOX", (0, 0), (-1, -1), 0.5, border_c),
                        ("LEFTPADDING", (0, 0), (-1, -1), 6),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                        ("TOPPADDING", (0, 0), (-1, -1), 4),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ]))
                    story.append(c_tbl)
                    story.append(Spacer(1, 3))

    # 3. Execution Log (run.log)
    log_path = outputs_dir / "run.log"
    if log_path.exists():
        story.append(NextPageTemplate("landscape"))
        story.append(PageBreak())
        story.append(Paragraph("Section 2 — Benchmark Execution Output (run.log)", h1_s))
        raw_lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        wrapped_log: list[str] = []
        for ln in raw_lines:
            wrapped_log.extend(_wrap_code_line(ln, max_chars=158))
        chunk_size = 52
        for start in range(0, max(1, len(wrapped_log)), chunk_size):
            chunk = "\n".join(wrapped_log[start : start + chunk_size]) or " "
            l_tbl = Table([[Preformatted(chunk, log_s)]], colWidths=[l_w - 2 * margin])
            l_tbl.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), code_bg),
                ("BOX", (0, 0), (-1, -1), 0.5, border_c),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]))
            story.append(l_tbl)
            story.append(Spacer(1, 3))
    else:
        story.append(NextPageTemplate("landscape"))

    # 4. Paper Tables (landscape for crisp full-width columns)
    tables_dir = outputs_dir / "tables"
    if tables_dir.exists():
        story.append(PageBreak())
        story.append(Paragraph("Section 3 — Publication Tables &amp; Statistical Significance", h1_s))
        avail_w = l_w - 2 * margin

        def _fmt_cell(col_name: str, val: Any) -> str:
            if pd.isna(val):
                return ""
            if isinstance(val, (float, int)) and not isinstance(val, bool):
                if isinstance(val, float):
                    if "ms/1k" in col_name:
                        return f"{val:.1f}"
                    return f"{val:.4f}"
            return str(val)

        def _compute_col_widths(cols: list[str], df: pd.DataFrame, total_w: float) -> list[float]:
            weights: list[float] = []
            for c in cols:
                max_len = len(str(c))
                for v in df[c]:
                    s_len = len(_fmt_cell(str(c), v))
                    if s_len > max_len:
                        max_len = s_len
                weights.append(float(max(6, min(34, max_len))))
            w_sum = sum(weights) or 1.0
            return [total_w * (w / w_sum) for w in weights]

        for t_title, fname in TABLE_ORDER:
            csv_p = tables_dir / fname
            if not csv_p.exists():
                continue
            df = pd.read_csv(csv_p)
            cols = [str(c) for c in df.columns]
            t_rows = [[Paragraph(html.escape(c), tbl_hdr_s) for c in cols]]
            for _, row in df.iterrows():
                t_rows.append([
                    Paragraph(html.escape(_fmt_cell(c, row[c])), tbl_cell_s)
                    for c in cols
                ])
            col_w = _compute_col_widths(cols, df, avail_w)
            tbl = Table(t_rows, colWidths=col_w, repeatRows=1)
            tbl.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), accent),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, subtle_bg]),
                ("GRID", (0, 0), (-1, -1), 0.35, border_c),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 2.4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.4),
            ]))
            block = [Paragraph(html.escape(t_title), caption_s), tbl, Spacer(1, 0.22 * cm)]
            if len(df) <= 22:
                story.append(KeepTogether(block))
            else:
                story.extend(block)

    # 5. Publication Figures (1 per landscape page, crisp full size)
    figures_dir = outputs_dir / "figures"
    if figures_dir.exists():
        avail_w = l_w - 2 * margin
        avail_h = l_h - 2 * margin - 1.7 * cm
        first_fig = True
        for f_title, fname in FIGURE_ORDER:
            img_p = figures_dir / fname
            if not img_p.exists():
                continue
            story.append(PageBreak())
            if first_fig:
                story.append(Paragraph("Section 4 — Publication Figures (300-DPI Exports)", h1_s))
                first_fig = False
                max_h = avail_h - 0.9 * cm
            else:
                max_h = avail_h
            story.append(Paragraph(html.escape(f_title), caption_s))
            with PILImage.open(img_p) as im:
                iw, ih = im.size
            scale = min(avail_w / float(iw), max_h / float(ih))
            buf = _compress_image_for_pdf(img_p)
            story.append(RLImage(buf, width=iw * scale, height=ih * scale))

    doc.build(story)
    size_mb = out_pdf.stat().st_size / (1024.0 * 1024.0)
    print(f"[OK] Built single PDF report: {out_pdf} ({size_mb:.2f} MB)", flush=True)
    return out_pdf


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync Kaggle outputs (incl. figures) and build full PDF report.")
    parser.add_argument("--outputs-dir", type=Path, default=Path("/kaggle/working/outputs"))
    parser.add_argument("--notebook", type=Path, default=Path("/tmp/repo/kaggle/run_kaggle.ipynb"))
    parser.add_argument("--sync-dir", type=Path, default=Path("/tmp/repo/results/kaggle_latest"))
    parser.add_argument("--run-mode", type=str, default=None)
    parser.add_argument("--skip-sync", action="store_true")
    parser.add_argument("--skip-pdf", action="store_true")
    args = parser.parse_args()

    if not args.skip_sync:
        sync_outputs(args.outputs_dir, args.sync_dir)
        print(f"[OK] Synced logs, summary, metrics, tables, and figures -> {args.sync_dir}", flush=True)

    if not args.skip_pdf:
        out_pdf = args.sync_dir / "full_notebook_report.pdf"
        build_pdf_report(
            notebook_path=args.notebook,
            outputs_dir=args.outputs_dir,
            out_pdf=out_pdf,
            run_mode=args.run_mode,
        )


if __name__ == "__main__":
    main()
