"""
ResearchFlow 文件导出工具
========================
支持将生成的内容导出为 Markdown、Word、PDF 格式。
"""

import os
from pathlib import Path

from utils.logger import logger


def export_to_markdown(content: str, output_path: str) -> str:
    """
    将内容导出为 Markdown 文件。

    Args:
        content: Markdown 格式的文本内容
        output_path: 输出文件路径

    Returns:
        实际保存的文件路径
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        f.write(content)

    logger.info(f"Markdown 文件已保存至: {path}")
    return str(path)


def export_to_word(content: str, output_path: str, title: str = "ResearchFlow 报告") -> str:
    """
    将 Markdown 内容导出为 Word (.docx) 文件。

    Args:
        content: Markdown 格式的文本内容
        output_path: 输出文件路径
        title: 文档标题

    Returns:
        实际保存的文件路径
    """
    from docx import Document
    from docx.shared import Pt, Inches
    from docx.enum.text import WD_ALIGN_PARAGRAPH

    doc = Document()

    # 添加标题
    heading = doc.add_heading(title, level=0)
    heading.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # 简单的 Markdown 解析：按行处理标题和正文
    for line in content.split("\n"):
        line = line.strip()
        if not line:
            continue

        # 处理标题
        if line.startswith("### "):
            doc.add_heading(line[4:], level=3)
        elif line.startswith("## "):
            doc.add_heading(line[3:], level=2)
        elif line.startswith("# "):
            doc.add_heading(line[2:], level=1)
        # 处理列表项
        elif line.startswith("- ") or line.startswith("* "):
            doc.add_paragraph(line[2:], style="List Bullet")
        elif len(line) > 2 and line[0].isdigit() and line[1] == ".":
            doc.add_paragraph(line[3:], style="List Number")
        # 处理普通段落
        else:
            para = doc.add_paragraph(line)
            para.paragraph_format.space_after = Pt(6)

    # 保存文件
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(path))

    logger.info(f"Word 文件已保存至: {path}")
    return str(path)


def export_to_pdf(content: str, output_path: str) -> str:
    """
    将 Markdown 内容导出为 PDF 文件。
    使用 weasyprint 将 HTML 转为 PDF。

    Args:
        content: Markdown 格式的文本内容
        output_path: 输出文件路径

    Returns:
        实际保存的文件路径
    """
    import markdown

    # Markdown → HTML
    html_content = markdown.markdown(
        content,
        extensions=["tables", "fenced_code", "codehilite"],
    )

    # 添加基本样式
    styled_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <style>
            body {{
                font-family: "SimSun", "Times New Roman", serif;
                line-height: 1.8;
                max-width: 800px;
                margin: 0 auto;
                padding: 40px;
                color: #333;
            }}
            h1, h2, h3 {{ color: #1a1a2e; }}
            code {{
                background: #f4f4f4;
                padding: 2px 6px;
                border-radius: 3px;
            }}
            pre {{
                background: #f4f4f4;
                padding: 16px;
                border-radius: 4px;
                overflow-x: auto;
            }}
            blockquote {{
                border-left: 3px solid #4a90d9;
                margin-left: 0;
                padding-left: 16px;
                color: #666;
            }}
        </style>
    </head>
    <body>
        {html_content}
    </body>
    </html>
    """

    # HTML → PDF
    try:
        from weasyprint import HTML

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        HTML(string=styled_html).write_pdf(str(path))
        logger.info(f"PDF 文件已保存至: {path}")
        return str(path)
    except ImportError:
        logger.warning("weasyprint 未安装，回退为保存 HTML 文件")
        html_path = output_path.replace(".pdf", ".html")
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(styled_html)
        return html_path
