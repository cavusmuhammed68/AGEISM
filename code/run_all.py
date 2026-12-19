"""Run the complete AGESIM / SAGE-Net pipeline: python run_all.py

Everything is written under <base>/results (figures at 600 dpi, tables as csv/xlsx/tex). The base folder is the
Windows path in config.py; set the environment variable AGESIM_BASE_DIR to use another location.
"""
from __future__ import annotations

import time

import config
import run_00_framework_schematic as s0
import run_01_data_audit as s1
import run_02_state_panel_maps as s2
import run_03_pathway_model as s3
import run_04_filing_cv as s4
import run_05_explain as s5
import run_06_benchmarks_refs as s6
import run_07_compile_outputs as s7
import utils_io as U

log = U.get_logger("run_all")


def main() -> None:
    config.ensure_dirs()
    t0 = time.time()
    for name, step in [("framework schematic", s0.main), ("data audit", s1.main), ("state panel and maps", s2.main),
                       ("pathway model", s3.main), ("filing cross-validation", lambda: s4.main(budget_seconds=1e9)),
                       ("explanations", s5.main), ("benchmarks", s6.main), ("compile outputs", s7.main)]:
        t = time.time()
        log.info("START %s", name)
        step()
        log.info("DONE  %s (%.0f s)", name, time.time() - t)
    log.info("pipeline finished in %.1f minutes. Results: %s", (time.time() - t0) / 60, config.RESULTS_DIR)


if __name__ == "__main__":
    main()
