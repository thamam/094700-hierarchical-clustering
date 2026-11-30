#!/usr/bin/env python3
"""Headless two-session isolation test against a running Lecture 3 Dash app.

    python browser_isolation_test.py http://127.0.0.1:7860
    python browser_isolation_test.py https://tomerhamam-094700-hierarchical-clustering.hf.space [--shot DIR]

Not installed into the Docker image (.dockerignore excludes tests/ and this
file is not copied unless present at upload time; keep it out of the Space).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright, TimeoutError as PwTimeout


def wait_ready(page, timeout=60_000):
    page.wait_for_selector("#btn-generate", timeout=timeout)
    page.wait_for_selector("#data-desc", timeout=timeout)
    # Dash has finished the first layout callback once the description exists
    page.wait_for_function(
        "() => (document.querySelector('#data-desc')||{}).textContent && "
        "document.querySelector('#data-desc').textContent.includes('seed')",
        timeout=timeout,
    )


def desc(page) -> str:
    return (page.locator("#data-desc").inner_text() or "").strip()


def status(page) -> str:
    loc = page.locator("#status")
    return (loc.inner_text() or "").strip() if loc.count() else ""


def badges_text(page) -> str:
    loc = page.locator("#badges")
    return (loc.inner_text() or "").strip() if loc.count() else ""


def set_seed(page, seed: int):
    """Set a dcc.Input the way React/Dash listens (fill() alone is ignored)."""
    page.evaluate(
        """(val) => {
            const el = document.querySelector('#seed');
            const proto = Object.getOwnPropertyDescriptor(
                window.HTMLInputElement.prototype, 'value');
            proto.set.call(el, String(val));
            if (el._valueTracker) el._valueTracker.setValue('');
            const key = Object.keys(el).find(k => k.startsWith('__reactProps$'));
            if (key && el[key] && typeof el[key].onChange === 'function') {
                el[key].onChange({target: el, currentTarget: el, type: 'change'});
            } else {
                el.dispatchEvent(new Event('input', {bubbles: true}));
                el.dispatchEvent(new Event('change', {bubbles: true}));
            }
        }""",
        seed,
    )
    page.wait_for_function(
        "(s) => document.querySelector('#seed').value === String(s)",
        arg=seed,
        timeout=5_000,
    )


def select_shape(page, label: str):
    """Open the Shape dropdown and pick an option by visible label."""
    # dcc.Dropdown#shape: click the control, then the menu item
    dd = page.locator("#shape")
    dd.click()
    page.locator("div.Select-option, div[class*='option'], [role='option']").filter(
        has_text=label
    ).first.click()


def generate_and_run(page, seed: int, shape_label: str | None = None):
    set_seed(page, seed)
    if shape_label:
        select_shape(page, shape_label)
    page.locator("#btn-generate").click()
    page.wait_for_function(
        """(seed) => {
            const t = (document.querySelector('#data-desc')||{}).textContent || '';
            return t.includes('seed ' + seed);
        }""",
        arg=seed,
        timeout=30_000,
    )
    page.locator("#btn-run").click()
    # After Run in Final mode: status mentions Final result / merges
    page.wait_for_function(
        """() => {
            const t = (document.querySelector('#status')||{}).textContent || '';
            const b = (document.querySelector('#badges')||{}).textContent || '';
            return t.includes('Final result') && b.includes('✓');
        }""",
        timeout=60_000,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url", nargs="?", default="http://127.0.0.1:7860")
    ap.add_argument("--shot", default="")
    ap.add_argument("--prefix", default="local")
    args = ap.parse_args()
    url = args.url.rstrip("/")
    shot_dir = Path(args.shot) if args.shot else None
    if shot_dir:
        shot_dir.mkdir(parents=True, exist_ok=True)

    errors = []

    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path="/usr/bin/google-chrome",
            args=["--headless=new", "--no-sandbox", "--disable-dev-shm-usage",
                  "--window-size=1920,1080"],
        )
        ctx_a = browser.new_context(viewport={"width": 1920, "height": 1080})
        ctx_b = browser.new_context(viewport={"width": 1920, "height": 1080})
        page_a = ctx_a.new_page()
        page_b = ctx_b.new_page()

        print(f"opening {url} in two isolated browser contexts ...")
        page_a.goto(url, wait_until="domcontentloaded", timeout=90_000)
        page_b.goto(url, wait_until="domcontentloaded", timeout=90_000)
        wait_ready(page_a)
        wait_ready(page_b)
        print("  both sessions loaded")
        print("  A initial:", desc(page_a))
        print("  B initial:", desc(page_b))

        print("  A: Generate seed=7, then Run")
        generate_and_run(page_a, 7)
        a_desc, a_status, a_badges = desc(page_a), status(page_a), badges_text(page_a)
        print("  A after:", a_desc)
        print("  A status:", a_status)
        print("  A badges:", a_badges.replace("\n", " | "))

        print("  B: Generate seed=99, then Run")
        generate_and_run(page_b, 99)
        b_desc, b_status, b_badges = desc(page_b), status(page_b), badges_text(page_b)
        print("  B after:", b_desc)
        print("  B status:", b_status)
        print("  B badges:", b_badges.replace("\n", " | "))

        # Re-read A after B has finished, to prove A was not overwritten
        a_desc2, a_status2, a_badges2 = desc(page_a), status(page_a), badges_text(page_a)
        print("  A re-read after B:", a_desc2)

        def fail(msg):
            errors.append(msg)
            print("  FAIL:", msg)

        if "seed 7" not in a_desc:
            fail(f"A should show seed 7, got: {a_desc!r}")
        if "seed 99" not in b_desc:
            fail(f"B should show seed 99, got: {b_desc!r}")
        if a_desc2 != a_desc:
            fail(f"A's data-desc changed after B ran: {a_desc!r} -> {a_desc2!r}")
        if "seed 99" in a_desc2:
            fail("session leak: A's view picked up B's dataset")
        if "seed 7" in b_desc:
            fail("session leak: B's view picked up A's dataset")
        if "✓" not in a_badges2 or "Final result" not in a_status2:
            fail("A lost its cached Run result after B ran")
        if "✓" not in b_badges or "Final result" not in b_status:
            fail("B did not keep its own Run result")
        # different data: n is 60 default for both, but desc strings must differ
        if a_desc2 == b_desc:
            fail("A and B descriptions are identical; isolation not demonstrated")

        if shot_dir:
            pa = shot_dir / f"{args.prefix}_session_a.png"
            pb = shot_dir / f"{args.prefix}_session_b.png"
            page_a.screenshot(path=str(pa), full_page=False)
            page_b.screenshot(path=str(pb), full_page=False)
            print(f"  screenshots: {pa} {pb}")

        browser.close()

    if errors:
        print("\nISOLATION TEST FAILED:")
        for e in errors:
            print(" -", e)
        sys.exit(1)
    print("\nISOLATION TEST PASSED: two concurrent sessions kept independent data and caches")
    sys.exit(0)


if __name__ == "__main__":
    main()
