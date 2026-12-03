"""Session 3: turn the Session 2 dataset into tiny-voca training inputs.

  manifests  data/processed/metadata.csv -> data/processed/{train,validation,test}.jsonl
             (input rows for `python -m tiny_voca.prepare`; one file per split)
  subsets    <annotation dir>/train.jsonl -> train_broad.jsonl (stage 1) and train_cs.jsonl (stage 2),
             written next to annotations.json so tiny-voca accepts them as manifests of the same run
  stats      per-split and per-category counts of an annotation run (accepted / rejected)

Mapping (tiny-voca/apptor conventions):
  * voice female -> F2, male -> M2 (apptor: F2 female, M2 male; the embedding rows we fine-tune)
  * split val -> validation; TEST_SENTENCES validation sentences move to test, because
    tiny_voca.annotate only marks a run complete when train, validation and test all exist
  * audio stays a path relative to data/processed/ (prepare resolves it from the JSONL's folder)
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
VOICE_ID = {"female": "F2", "male": "M2"}
TEST_SENTENCES = 20
SEED = 2034


def cmd_manifests(args) -> int:
    rows = list(csv.DictReader(open(PROCESSED / "metadata.csv", encoding="utf-8")))
    val_text_ids = sorted({r["text_id"] for r in rows if r["split"] == "val"})
    # Mixed categories: take test sentences round-robin over categories.
    by_cat = defaultdict(list)
    cat_of = {r["text_id"]: r["category"] for r in rows}
    for t in val_text_ids:
        by_cat[cat_of[t]].append(t)
    rng = random.Random(SEED)
    for ids in by_cat.values():
        rng.shuffle(ids)
    test_ids: list[str] = []
    while len(test_ids) < TEST_SENTENCES and any(by_cat.values()):
        for cat in sorted(by_cat):
            if by_cat[cat] and len(test_ids) < TEST_SENTENCES:
                test_ids.append(by_cat[cat].pop())
    test_ids_set = set(test_ids)

    out = {"train": [], "validation": [], "test": []}
    for r in rows:
        split = "train" if r["split"] == "train" else ("test" if r["text_id"] in test_ids_set else "validation")
        out[split].append({
            "id": r["id"], "audio": r["audio"], "text": r["text"], "voice_id": VOICE_ID[r["voice"]], "split": split,
            "text_id": r["text_id"], "origin": r["category"], "source_license": r["license"],
            "teacher_model": r["teacher_model"],
        })
    for split, items in out.items():
        path = PROCESSED / f"{split}.jsonl"
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            for item in items:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"{path.name}: {len(items)} rows, voices {dict(Counter(i['voice_id'] for i in items))}, "
              f"cs {sum(i['origin'] != 'broad' for i in items)}")
    # Leakage guard (tiny-voca also refuses it): no sentence in two splits.
    seen = {}
    for split, items in out.items():
        for i in items:
            if seen.setdefault(i["text_id"], split) != split:
                raise SystemExit(f"sentence {i['text_id']} in two splits")
    print("no sentence appears in two splits")
    return 0


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _origin(row: dict) -> str:
    return (row.get("provenance") or {}).get("origin") or "unknown"


def cmd_subsets(args) -> int:
    ann = Path(args.annotation)
    rows = _read(ann / "train.jsonl")
    groups = {"train_broad.jsonl": [r for r in rows if _origin(r) == "broad"],
              "train_cs.jsonl": [r for r in rows if _origin(r) not in ("broad", "unknown")]}
    if any(_origin(r) == "unknown" for r in rows):
        raise SystemExit("rows without provenance.origin; re-run manifests/prepare")
    for name, items in groups.items():
        with open(ann / name, "w", encoding="utf-8", newline="\n") as fh:
            for r in items:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{name}: {len(items)} rows")
    return 0


def cmd_stats(args) -> int:
    ann = Path(args.annotation)
    report = {}
    # Rejected rows carry no provenance: look their category up in the split manifests by id.
    origin_by_id = {}
    for split in ("train", "validation", "test"):
        path = PROCESSED / f"{split}.jsonl"
        if path.exists():
            origin_by_id.update({r["id"]: r.get("origin", "unknown") for r in _read(path)})
    for split in ("train", "validation", "test"):
        acc = _read(ann / f"{split}.jsonl") if (ann / f"{split}.jsonl").exists() else []
        rej = _read(ann / f"{split}.rejected.jsonl") if (ann / f"{split}.rejected.jsonl").exists() else []
        cats = defaultdict(lambda: [0, 0])
        for r in acc:
            cats[_origin(r)][0] += 1
        for r in rej:
            cats[origin_by_id.get(r.get("id"), _origin(r))][1] += 1
        reasons = Counter(str(r.get("reason") or r.get("reasons") or r.get("qc", {}).get("reason", "?"))[:60] for r in rej)
        report[split] = {"accepted": len(acc), "rejected": len(rej),
                         "by_category": {k: {"accepted": a, "rejected": b} for k, (a, b) in sorted(cats.items())},
                         "reasons": dict(reasons.most_common(10))}
        print(f"{split}: {len(acc)} accepted, {len(rej)} rejected; top reasons {dict(reasons.most_common(3))}")
    (ann / "session3_stats.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("manifests")
    for name in ("subsets", "stats"):
        p = sub.add_parser(name)
        p.add_argument("--annotation", required=True, help="annotation output directory")
    args = ap.parse_args()
    return {"manifests": cmd_manifests, "subsets": cmd_subsets, "stats": cmd_stats}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
