"""Step 7: compile all tables into one workbook and write a manifest of every figure and table."""
from __future__ import annotations

import pandas as pd
from PIL import Image

import config
import tables as T
import utils_io as U

Image.MAX_IMAGE_PIXELS = None
log = U.get_logger("step07")


def main() -> None:
    config.ensure_dirs()
    wb = T.compile_workbook()
    rows = []
    for p in sorted(config.FIG_DIR.glob("*.png")):
        with Image.open(p) as im:
            dpi = im.info.get("dpi", (0, 0))[0]
            rows.append({"item": p.name, "type": "figure", "pixels": f"{im.size[0]} x {im.size[1]}", "dpi": round(float(dpi)), "size_mb": round(p.stat().st_size / 1e6, 2)})
    for p in sorted(config.TAB_DIR.glob("Table_*.csv")):
        rows.append({"item": p.name, "type": "table", "pixels": "", "dpi": "", "size_mb": round(p.stat().st_size / 1e6, 3)})
    man = pd.DataFrame(rows)
    man.to_csv(config.RESULTS_DIR / "manifest.csv", index=False)
    log.info("workbook %s | %d figures | %d tables", wb, int((man["type"] == "figure").sum()), int((man["type"] == "table").sum()))


if __name__ == "__main__":
    main()
