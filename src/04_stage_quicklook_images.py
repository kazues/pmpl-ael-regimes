#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
04_stage_quicklook_images.py
============================
Collect the PMPL quick-look images (files v3_bsr_YYYYMMDD.gif under per-year
`bsr` folders) for a list of dates into one flat directory.

Why this is needed. The clustering script treats each entry of its
comma-separated --input_dirs as a separate *modality*, so the seven per-year
directories cannot simply be listed. Pointing it at the parent directory with
--recursive is not safe either: the `snr` folders contain files carrying the same
8-digit date token as the `bsr` folders, and which one wins depends on path
sort order. Staging a flat, bsr-only directory removes both hazards.

By default symlinks are created, so nothing is copied and the staged directory
costs no disk space. Use --copy on filesystems where symlinks are awkward.

Usage
-----
  python src/04_stage_quicklook_images.py \
      --source <QUICKLOOK_ROOT> \
      --dates  outputs/detection/target_list.txt \
      --out    outputs/bsr_staged

  # then, one modality, no --recursive:
  python src/05_cluster_images.py \
      --input_dirs outputs/bsr_staged --list_file <dates> ...
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

IMG_EXTS = {".gif", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
DATE_RE = re.compile(r"(\d{8})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, type=Path,
                    help="root holding the per-year bsr directories, e.g. .../PMPL")
    ap.add_argument("--dates", required=True, type=Path,
                    help="text file of YYYYMMDD, one per line")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--pattern", default="bsr",
                    help="only files whose parent directory has this name (default: bsr)")
    ap.add_argument("--copy", action="store_true", help="copy instead of symlinking")
    args = ap.parse_args()

    wanted = [d.strip() for d in args.dates.read_text().split("\n") if d.strip()]

    # index every candidate image by its 8-digit token, restricted to `pattern` dirs
    index: dict[str, list[Path]] = {}
    for p in sorted(args.source.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMG_EXTS:
            continue
        if args.pattern and p.parent.name != args.pattern:
            continue
        m = DATE_RE.search(p.name)
        if m:
            index.setdefault(m.group(1), []).append(p)

    args.out.mkdir(parents=True, exist_ok=True)
    staged, missing, ambiguous = 0, [], []

    for d in wanted:
        cands = index.get(d, [])
        if not cands:
            missing.append(d)
            continue
        if len(cands) > 1:
            ambiguous.append((d, [str(c) for c in cands]))
        src = cands[0]
        dst = args.out / src.name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        if args.copy:
            shutil.copy2(src, dst)
        else:
            dst.symlink_to(src.resolve())
        staged += 1

    print(f"requested {len(wanted)} dates")
    print(f"staged    {staged} images into {args.out}"
          f" ({'copies' if args.copy else 'symlinks'})")
    if ambiguous:
        print(f"WARNING: {len(ambiguous)} dates matched more than one file; the first was used")
        for d, c in ambiguous[:5]:
            print(f"   {d}: {c}")
    if missing:
        print(f"WARNING: no image found for {len(missing)} dates")
        print("   " + ", ".join(missing[:20]) + (" ..." if len(missing) > 20 else ""))
        (args.out.parent / "staging_missing_dates.txt").write_text(
            "\n".join(missing) + "\n", encoding="utf-8")
    if staged != len(wanted):
        raise SystemExit("Not every date could be staged; see the warnings above.")


if __name__ == "__main__":
    main()
