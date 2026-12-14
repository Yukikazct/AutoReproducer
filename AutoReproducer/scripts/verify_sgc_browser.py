"""Audit the optional SGC preset through an already running Streamlit instance."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.verify_browser_pdf_holdout import (
    cleanup_evidence, verify_report_reconnect, verify_strict_report,
    visible_panel_control, wait_for_submitted_progress,
)
from src.holdout_registry import product_hashes
from src.sgc_profile import SGC_PDF_SHA256, SGC_PROFILE_ID


def main(args):
    from frontend.backend_pipeline import ProgressStore
    from playwright.sync_api import sync_playwright

    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}', args.tag):
        raise ValueError("Invalid SGC run tag")
    root = Path(os.environ.get("AUTOREPRO_DATA_ROOT", ROOT / "data")).resolve()
    deps = Path(os.environ.get("AUTOREPRO_DEPS_ROOT", root / "deps")).resolve()
    runtime = root / "runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    pdf = ROOT / "examples/papers/pdf/sgc_1902.07153_holdout_01.pdf"
    assert hashlib.sha256(pdf.read_bytes()).hexdigest() == SGC_PDF_SHA256
    frozen = product_hashes(ROOT)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel=args.browser_channel)
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        try:
            page.goto(f"http://localhost:{args.port}", wait_until="domcontentloaded")
            page.get_by_role("heading", name="论文复现工作台", exact=True).wait_for(timeout=60000)
            mock = visible_panel_control(page, "运行环境", "Mock 演示模式（无需 API）")
            if mock.is_checked():
                mock.set_checked(False)
            page.get_by_text("上传PDF", exact=True).click()
            page.get_by_test_id("stFileUploader").locator('input[type="file"]').set_input_files(str(pdf))
            # Streamlit visually hides its native checkbox behind a styled label.
            page.get_by_text("复现 SGC 表 2（三个数据集，各 10 次）", exact=True).click(timeout=90000)
            page.get_by_text("无需 API。按作者说明运行", exact=False).wait_for()
            before = set(runtime.glob("progress_*.jsonl"))
            page.get_by_role("button", name="开始复现", exact=True).click()
            progress = wait_for_submitted_progress(page, runtime, before, time.monotonic() + 90)
            print(progress, flush=True)
            previous = None
            deadline = time.monotonic() + 1800
            while time.monotonic() < deadline:
                snapshot = ProgressStore.read_snapshot(str(progress))
                if previous != snapshot["state"]:
                    previous = snapshot["state"]
                    print(previous, flush=True)
                if snapshot["done"]:
                    break
                page.wait_for_timeout(2000)
            else:
                raise TimeoutError("SGC run did not finish within 30 minutes")
            result = snapshot["result"]
            data = result["data"]
            assert result["state"] == "COMPLETED", result.get("error")
            assert data["experiment_spec"]["id"] == SGC_PROFILE_ID
            assert data["pdf_resolution"]["sha256"] == SGC_PDF_SHA256
            assert not any(snapshot[name] for name in ("active_runs", "active_workers", "active_executions"))
            validation = data["validation"]
            assert validation["is_reproduced"] is True
            assert validation["protocol_pass"] and validation["independent_metrics_pass"]
            assert data["execution"]["protocol_verification"]["optimizer_steps"] == 4500
            assert len(validation["comparisons"]) == 3 and len(validation["controls"]) == 1
            assert all(row["actual_runs"] == 10 for row in validation["comparisons"] + validation["controls"])
            page.get_by_text("SGC 表 2 的三个引文网络实验已完成，独立数值验收通过。", exact=True).first.wait_for(timeout=60000)
            for row in validation["comparisons"]:
                page.get_by_text(f"实测 {row['actual']:.2f}%", exact=False).first.wait_for()
            # The fixed preset publishes the same independent comparison schema.
            checks = verify_report_reconnect(page, args, progress, runtime, result)
            report = (runtime / f"{args.tag}_downloaded_report.md").read_text(encoding="utf-8")
            verify_strict_report(report, validation)
            assert report.count("| Citeseer（对照） | 100 |") == 1
            with zipfile.ZipFile(runtime / f"{args.tag}_downloaded_report.zip") as archive:
                for suffix in ("_execution.txt", "_details.md"):
                    name, = [entry for entry in archive.namelist() if entry.endswith(suffix)]
                    log = archive.read(name).decode("utf-8")
                    assert log.index("[sgc_train]") < log.index("[sgc_verify]")
                    assert log.count("Validation Accuracy:") == log.count("Test Accuracy:") == 40
                    assert len(re.findall(r"test=\d+/1000\b", log)) == 40
            checks["complete_training_and_verification_logs"] = True
            cleanup = cleanup_evidence(result, root, deps)
            assert cleanup["passed"], cleanup["checks"]
            assert product_hashes(ROOT) == frozen
            summary = {"run_dir": data["run_dir"], "report": result["report_path"],
                       "checks": checks, "cleanup": cleanup["checks"], "progress": progress.name,
                       "input_sha256": SGC_PDF_SHA256, "validation": validation}
            (runtime / f"{args.tag}_acceptance.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"Verified {data['run_dir']}", flush=True)
        finally:
            page.screenshot(path=str(runtime / f"{args.tag}_final.png"), full_page=True)
            browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--browser-channel", default="msedge")
    parser.add_argument("--tag", default="sgc")
    parser.set_defaults(strict_validation=True)
    main(parser.parse_args())
