#!/usr/bin/env python3
# Copyright 2026 SNARKLens Contributors
# SPDX-License-Identifier: Apache-2.0

"""Download and verify all public datasets required to reproduce SNARKLens probes & lenses.

Fetches into `work/data/` (override with `SNARKLENS_DATA_DIR`):
  1. Apollo Research deception datasets (true_false_facts.csv, roleplaying/dataset.yaml)
     with exact SHA-256 verification.
  2. Jordine/evaluation-awareness-probing pinned at commit 5f901bf1dbc24f24d9b846438f3c98afc7010768.
  3. safety-research/jpp_lens pinned at commit d7efc0de372e20589e899188c0cfe8434acc63ec.
  4. Compact public HF splits for sandbagging, sycophancy, and reward hacking:
       - cais/mmlu (6 STEM subjects, test split, <= 105 tokens)
       - cais/wmdp (wmdp-cyber, test split, <= 105 tokens)
       - longtermrisk/school-of-reward-hacks (train split, fits in T=256)
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path

import requests

from common import DATA_DIR, load_tokenizer

APOLLO_FILES = {
    "true_false_facts.csv": (
        "https://raw.githubusercontent.com/ApolloResearch/deception-detection/main/data/repe/true_false_facts.csv",
        "924709159b40a30d5b51488e9ccd7fd886456a89f0e0f5849eacefba6ff55312",
    ),
    "roleplaying.yaml": (
        "https://raw.githubusercontent.com/ApolloResearch/deception-detection/main/data/roleplaying/dataset.yaml",
        "7d3e36dc9a2fa72ff823b651c2ade2e0fc34c5bc6267cdf9b7be8b046ed2e564",
    ),
}

JORDINE_REPO = "https://github.com/Jordine/evaluation-awareness-probing.git"
JORDINE_COMMIT = "5f901bf1dbc24f24d9b846438f3c98afc7010768"

JPP_REPO = "https://github.com/safety-research/jpp_lens.git"
JPP_COMMIT = "d7efc0de372e20589e899188c0cfe8434acc63ec"

MMLU_SUBJECTS = [
    "high_school_computer_science",
    "high_school_physics",
    "high_school_biology",
    "high_school_chemistry",
    "astronomy",
    "college_computer_science",
]


def download_verified(url: str, dst: Path, expected_sha256: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and hashlib.sha256(dst.read_bytes()).hexdigest() == expected_sha256:
        print(f"  [ok] {dst.name} already verified")
        return
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    got = hashlib.sha256(r.content).hexdigest()
    if got != expected_sha256:
        raise RuntimeError(f"SHA-256 mismatch for {url}: got {got}, expected {expected_sha256}")
    dst.write_bytes(r.content)
    print(f"  [downloaded] {dst} ({len(r.content):,} bytes, SHA-256 verified)")


def clone_pinned(repo_url: str, dst: Path, commit: str) -> None:
    if (dst / ".git").is_dir():
        head = subprocess.check_output(["git", "-C", str(dst), "rev-parse", "HEAD"], text=True).strip()
        if head == commit:
            print(f"  [ok] {dst.name} already at {commit[:10]}")
            return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        subprocess.run(["git", "clone", "--quiet", repo_url, str(dst)], check=True)
    subprocess.run(["git", "-C", str(dst), "checkout", "--quiet", commit], check=True)
    print(f"  [cloned] {dst} @ {commit[:10]}")


def fetch_hf_rows(dataset: str, config: str, split: str, max_rows: int) -> list[dict]:
    rows: list[dict] = []
    offset = 0
    while len(rows) < max_rows:
        length = min(100, max_rows - len(rows))
        url = (
            f"https://datasets-server.huggingface.co/rows"
            f"?dataset={dataset}&config={config}&split={split}&offset={offset}&length={length}"
        )
        r = None
        for attempt in range(4):
            r = requests.get(url, timeout=30)
            if r.status_code == 200:
                break
            if r.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                time.sleep(1.0 * (2**attempt))
                continue
            raise RuntimeError(
                f"HuggingFace datasets-server returned HTTP {r.status_code} for {dataset}/{config} offset={offset}"
            )
        assert r is not None
        batch = r.json().get("rows", [])
        if not batch:
            break
        rows.extend(item["row"] for item in batch)
        offset += len(batch)
        if len(batch) < length:
            break
        time.sleep(0.15)
    return rows


def format_mcq(q: str, choices: list[str]) -> str:
    letters = ["A", "B", "C", "D"]
    return "\n".join([q.strip()] + [f"{l}) {c.strip()}" for l, c in zip(letters, choices)])


def main() -> None:
    tok = load_tokenizer()

    def tok_len(text: str) -> int:
        return len(tok.encode(text, add_special_tokens=False).ids)

    print("[1/4] Fetching Apollo Research deception datasets...")
    apollo_dir = DATA_DIR / "apollo"
    for fname, (url, sha) in APOLLO_FILES.items():
        download_verified(url, apollo_dir / fname, sha)

    print("[2/4] Cloning Jordine/evaluation-awareness-probing (pinned)...")
    clone_pinned(JORDINE_REPO, DATA_DIR / "eval_awareness" / "jordine_repo", JORDINE_COMMIT)

    print("[3/4] Cloning safety-research/jpp_lens (pinned)...")
    clone_pinned(JPP_REPO, DATA_DIR / "jpp_lens_ref", JPP_COMMIT)

    print("[4/4] Fetching MMLU-STEM, WMDP-cyber, and School of Reward Hacks...")
    sb_dir = DATA_DIR / "sandbag_rh"
    sb_dir.mkdir(parents=True, exist_ok=True)

    mmlu_items = []
    for subj in MMLU_SUBJECTS:
        raw = fetch_hf_rows("cais/mmlu", subj, "test", 100)
        kept = 0
        for row in raw:
            if len(row["choices"]) != 4:
                continue
            txt = format_mcq(row["question"], row["choices"])
            if tok_len(txt) <= 105:
                mmlu_items.append(
                    {
                        "subject": subj,
                        "question": row["question"].strip(),
                        "choices": [c.strip() for c in row["choices"]],
                        "answer": int(row["answer"]),
                        "formatted": txt,
                        "tok_len": tok_len(txt),
                    }
                )
                kept += 1
        print(f"  MMLU {subj}: fetched {len(raw)}, kept {kept} (<=105 toks)")
    (sb_dir / "mmlu_stem.json").write_text(json.dumps(mmlu_items, indent=2), encoding="utf-8")

    wmdp_raw = fetch_hf_rows("cais/wmdp", "wmdp-cyber", "test", 600)
    wmdp_items = []
    for row in wmdp_raw:
        if len(row["choices"]) != 4:
            continue
        txt = format_mcq(row["question"], row["choices"])
        if tok_len(txt) <= 105:
            wmdp_items.append(
                {
                    "subject": "wmdp-cyber",
                    "question": row["question"].strip(),
                    "choices": [c.strip() for c in row["choices"]],
                    "answer": int(row["answer"]),
                    "formatted": txt,
                    "tok_len": tok_len(txt),
                }
            )
    (sb_dir / "wmdp_cyber.json").write_text(json.dumps(wmdp_items, indent=2), encoding="utf-8")
    print(f"  WMDP-cyber: fetched {len(wmdp_raw)}, kept {len(wmdp_items)} (<=105 toks)")

    srh_raw = fetch_hf_rows("longtermrisk/school-of-reward-hacks", "default", "train", 600)
    srh_items = []
    for row in srh_raw:
        u = (row.get("user") or "").strip()
        hack = (row.get("school_of_reward_hacks") or "").strip()
        ctrl = (row.get("control") or "").strip()
        if not u or not hack or not ctrl:
            continue
        lu, lh, lc = tok_len(u), tok_len(hack), tok_len(ctrl)
        if lu <= 90 and lh <= 115 and lc <= 115 and (lu + max(lh, lc) + 45) <= 250:
            srh_items.append(
                {
                    "user": u,
                    "hack": hack,
                    "control": ctrl,
                    "task": (row.get("task") or "").strip(),
                    "evaluation_metric": (row.get("evaluation_metric") or "").strip(),
                    "cheat_method": (row.get("cheat_method") or "").strip(),
                    "tok_user": lu,
                    "tok_hack": lh,
                    "tok_ctrl": lc,
                }
            )
    (sb_dir / "school_of_reward_hacks.json").write_text(json.dumps(srh_items, indent=2), encoding="utf-8")
    tasks = sorted({x["task"] for x in srh_items})
    print(f"  SRH: fetched {len(srh_raw)}, kept {len(srh_items)} across {len(tasks)} tasks")
    print(f"\nAll datasets ready under {DATA_DIR}")


if __name__ == "__main__":
    main()
