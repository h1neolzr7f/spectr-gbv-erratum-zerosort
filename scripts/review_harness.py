#!/usr/bin/env python3
"""Stage 3 Automated Review & Readiness Harness for spectr-gbv-erratum-zerosort."""
from __future__ import annotations

import json
import os
import re
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEX_PATH = os.path.join(REPO_ROOT, "paper", "main.tex")
LEAN_PATH = os.path.join(REPO_ROOT, "lean", "SpecDecodeTreeOTInvariant.lean")
VERIF_PATH = os.path.join(REPO_ROOT, "reports", "verification_report.json")
OUT_PATH = os.path.join(REPO_ROOT, "reports", "review_harness_report.json")


def audit_claim_evidence() -> list[dict]:
    tex = open(TEX_PATH, encoding="utf-8").read()
    v = json.load(open(VERIF_PATH, encoding="utf-8"))
    lean_src = open(LEAN_PATH, encoding="utf-8").read()
    la = v["lean_kernel_audit"]
    rf = v["spectr_gbv_refutation"]
    lv = v["large_vocab_zipf_chi2"]

    checks = []
    expected = [
        ("Proof SHA-256", la["proof_sha256"]),
        ("Lean lines", str(la["static_hygiene"]["lines"])),
        ("Lean bytes", f"{la['static_hygiene']['bytes']:,}".replace(",", "{,}")),
        ("Public theorem count", str(la["static_hygiene"]["public_theorem_count"])),
        ("Definition count", str(la["static_hygiene"]["definition_count"])),
        ("Output prob 151/162", rf["output_prob_0"]),
        ("Exact TV 13/405", rf["exact_tv_distortion"]),
        ("No-H variant 1829/2025", rf["variant_no_H_output_prob_0"]),
        ("Grid 380/380", f"{rf['rational_grid_distorted']}/{rf['rational_grid_tested']}"),
        ("Max grid TV 11/100", rf["max_grid_tv_witness"]["tv_exact"]),
        ("Large-vocab K=2 SpecTr-GBV Chi2", f"{lv['k_sweep']['K=2']['spectr_gbv_chi2_df19']:,.2f}".replace(",", "{,}")),
        ("Large-vocab K=4 SpecTr-GBV Chi2", f"{lv['k_sweep']['K=4']['spectr_gbv_chi2_df19']:,.2f}".replace(",", "{,}")),
        ("Large-vocab K=8 SpecTr-GBV Chi2", f"{lv['k_sweep']['K=8']['spectr_gbv_chi2_df19']:,.2f}".replace(",", "{,}")),
        ("Large-vocab K=8 Greedy-OT Chi2", f"{lv['k_sweep']['K=8']['greedy_ot_chi2_df19']:.2f}"),
    ]
    for label, val in expected:
        ok = (val in tex) or (val.replace("{,}", "") in tex)
        checks.append({"check": f"Claim-Evidence: {label} ({val})", "pass": ok})

    # Verify all 12 public Lean declarations & exact line numbers appear in paper/main.tex
    missing_decls = []
    wrong_lines = []
    for th in la["public_theorems"]:
        if th["name"] not in lean_src or th["name"] not in tex:
            missing_decls.append(th["name"])
        elif not re.search(re.escape(th["name"]) + r"\}\s*&\s*" + str(th["line"]) + r"\b", tex):
            wrong_lines.append(f"{th['name']} (expected line {th['line']})")
    checks.append({
        "check": f"Lean declaration & line traceability ({len(la['public_theorems'])} theorems)",
        "pass": len(missing_decls) == 0 and len(wrong_lines) == 0,
        "missing": missing_decls,
        "wrong_lines": wrong_lines,
    })

    # LaTeX compilation log audit
    log_path = os.path.splitext(TEX_PATH)[0] + ".log"
    severe_overfull = []
    undef_refs = []
    if os.path.isfile(log_path):
        for line in open(log_path, encoding="utf-8", errors="replace"):
            m = re.search(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", line)
            if m and float(m.group(1)) > 10.0:
                severe_overfull.append(line.strip())
            if "Undefined" in line or "Multiply defined" in line or "LaTeX Error" in line or "There were undefined" in line:
                undef_refs.append(line.strip())
    checks.append({"check": "Compiled PDF exists", "pass": os.path.isfile(os.path.splitext(TEX_PATH)[0] + ".pdf")})
    checks.append({"check": "LaTeX zero severe Overfull hbox (>10pt)", "pass": len(severe_overfull) == 0, "hits": severe_overfull})
    checks.append({"check": "LaTeX zero Undefined refs/citations", "pass": len(undef_refs) == 0, "hits": undef_refs})
    gpu = json.load(open(os.path.join(REPO_ROOT, "data/gpu_equal_work_v2.json"), encoding="utf-8"))
    for label, val in [
        ("B1 sort_q", f"{gpu['B1']['primitive_microbench']['sort_q_ms']['median_ms']:.2f}"),
        ("B1 topk_p", f"{gpu['B1']['primitive_microbench']['topk_p_ms']['median_ms']:.2f}"),
        ("B8 sort_q", f"{gpu['B8']['primitive_microbench']['sort_q_ms']['median_ms']:.2f}"),
        ("B8 topk_p", f"{gpu['B8']['primitive_microbench']['topk_p_ms']['median_ms']:.2f}"),
        ("B1 zerosync", f"{gpu['B1']['complete_verifier_equal_work']['zerosync_got_block']['median_ms']:.2f}"),
        ("B8 zerosync", f"{gpu['B8']['complete_verifier_equal_work']['zerosync_got_block']['median_ms']:.2f}"),
    ]:
        checks.append({"check": f"Table3 matches raw JSON ({label}={val})", "pass": (val in tex)})
    return checks


def audit_zenodo_readiness() -> dict:
    def exists(rel: str) -> bool:
        return os.path.isfile(os.path.join(REPO_ROOT, rel))

    meta_checks = {
        ".zenodo.json exists": exists(".zenodo.json"),
        ".zenodo.json valid schema": False,
        "CITATION.cff exists": exists("CITATION.cff"),
        "LICENSE exists": exists("LICENSE"),
        "README.md exists": exists("README.md"),
    }
    if meta_checks[".zenodo.json exists"]:
        z = json.load(open(os.path.join(REPO_ROOT, ".zenodo.json"), encoding="utf-8"))
        meta_checks[".zenodo.json valid schema"] = all(k in z for k in ("title", "upload_type", "creators", "description", "license"))

    junk, abs_paths, secrets_hits = [], [], []
    total_bytes = 0
    for root, dirs, files in os.walk(REPO_ROOT):
        if ".git" in dirs:
            dirs.remove(".git")
        for fn in files:
            fp = os.path.join(root, fn)
            total_bytes += os.path.getsize(fp)
            if fn in (".DS_Store", "Thumbs.db") or "__pycache__" in fp:
                junk.append(fp)
            if fn.endswith((".py", ".sh", ".tex", ".md", ".toml", ".yml", ".yaml", ".json")) and fn != "verification_report.json":
                txt = open(fp, encoding="utf-8", errors="replace").read()
                if re.search(r"/(?:home|Users)/[a-zA-Z0-9._-]+/", txt):
                    abs_paths.append(os.path.relpath(fp, REPO_ROOT))
                if re.search(r"ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9]{20,}", txt):
                    secrets_hits.append(os.path.relpath(fp, REPO_ROOT))

    struct_checks = {
        "README entry point clear": exists("README.md"),
        "Ordered scripts/ present": os.path.isdir(os.path.join(REPO_ROOT, "scripts")),
        "Separated lean/ & paper/ & reports/": all(os.path.isdir(os.path.join(REPO_ROOT, d)) for d in ("lean", "paper", "reports")),
        "No junk files": len(junk) == 0,
        ".gitignore present": exists(".gitignore"),
    }
    repro_checks = {
        "lean-toolchain pinned": exists("lean/lean-toolchain"),
        "lakefile.toml present": exists("lean/lakefile.toml"),
        "No hardcoded absolute paths": len(abs_paths) == 0,
        "Makefile present": exists("Makefile"),
    }
    content_checks = {
        "Repo size < 100MB": total_bytes < 100 * 1024 * 1024,
        "Zero secrets/tokens detected": len(secrets_hits) == 0,
    }

    def pct(d: dict) -> float:
        return 100.0 * sum(1 for v in d.values() if v) / max(1, len(d))

    s_meta, s_struct, s_repro, s_content = pct(meta_checks), pct(struct_checks), pct(repro_checks), pct(content_checks)
    weighted = round(0.40 * s_meta + 0.25 * s_struct + 0.20 * s_repro + 0.15 * s_content, 1)
    return {
        "score": weighted,
        "badge": "READY" if weighted >= 90 else "NEEDS_WORK",
        "dimensions": {
            "metadata_40pct": {"score": s_meta, "checks": meta_checks},
            "structure_25pct": {"score": s_struct, "checks": struct_checks},
            "reproducibility_20pct": {"score": s_repro, "checks": repro_checks, "abs_path_files": abs_paths},
            "content_15pct": {"score": s_content, "checks": content_checks, "secret_hits": secrets_hits, "total_bytes": total_bytes},
        },
    }


def main() -> None:
    ce = audit_claim_evidence()
    zr = audit_zenodo_readiness()
    ok = all(c["pass"] for c in ce) and zr["score"] >= 90.0
    out = {"all_passed": ok, "claim_evidence": ce, "zenodo_readiness": zr}
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
