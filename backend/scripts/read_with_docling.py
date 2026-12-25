"""Read the pesticide registers with a second, independent PDF reader. Run on Kaggle (GPU), not on a laptop.

    python -m scripts.read_with_docling --out second_reader.json

build_knowledge_base --second-reader then keeps a dose only where both readers agree.
"""

import argparse
import json
from pathlib import Path

from scripts.build_knowledge_base import _PRODUCT_LINE, SOURCE_DIR, SOURCES, tidy


def rows_by_page(document) -> dict:
    """{page: [{"product": last product heading seen, "cells": [...]}]}. The heading carries over pages."""
    pages: dict = {}
    product = ""
    for table in document.tables:
        page = table.prov[0].page_no
        for cells in table.data.grid:
            texts = [tidy(c.text) for c in cells]
            different = list(dict.fromkeys(t for t in texts if t))
            if len(different) == 1 and _PRODUCT_LINE.search(different[0]):
                product = different[0]
            elif different:
                pages.setdefault(str(page), []).append({"product": product, "cells": texts})
    return pages


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions(do_ocr=False, do_table_structure=True)  # these PDFs have real text
    options.table_structure_options.mode = TableFormerMode.ACCURATE
    converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})
    result = {}
    for source in SOURCES:
        if source.kind == "register":
            path = next(SOURCE_DIR.glob(source.pattern))
            result[path.name] = rows_by_page(converter.convert(path).document)
            print(path.name, sum(map(len, result[path.name].values())), "rows", flush=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
