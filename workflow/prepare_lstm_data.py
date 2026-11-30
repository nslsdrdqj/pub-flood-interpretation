#!/usr/bin/env python3
"""从 CAMELS_merged 提取 LSTM 所需的两项动态变量、Q 和 27 项静态属性。"""

from __future__ import annotations

import argparse
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


DEFAULT_CAMELS_DIR = Path(
    "data/camels_merged"
)
DEFAULT_OUTPUT_DIR = Path(
    "sourceData"
)
DEFAULT_FOLDS_FILE = Path(
    "folds.csv"
)
DATE_COLUMN = "date"
DYNAMIC_COLUMNS = ["prcp", "tmean"]
TARGET_COLUMN = "Q"
BASIN_PATTERN = re.compile(r"^\d{8}$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camels-dir", type=Path, default=DEFAULT_CAMELS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--folds-file", type=Path, default=DEFAULT_FOLDS_FILE)
    return parser.parse_args()


def index_csv_files(root: Path) -> Dict[str, Path]:
    if not root.is_dir():
        raise FileNotFoundError(f"目录不存在：{root}")
    result: Dict[str, Path] = {}
    duplicates: Dict[str, List[Path]] = {}
    for path in sorted(root.rglob("*.csv")):
        if not BASIN_PATTERN.fullmatch(path.stem):
            continue
        if path.stem in result:
            duplicates.setdefault(path.stem, [result[path.stem]]).append(path)
        else:
            result[path.stem] = path
    if duplicates:
        raise ValueError(f"发现重复流域编号：{sorted(duplicates)[:10]}")
    if not result:
        raise FileNotFoundError(f"目录中没有八位流域编号 CSV：{root}")
    return result


def read_camels_basin(path: Path) -> pd.DataFrame:
    header = pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns.tolist()
    required_head = [DATE_COLUMN, *DYNAMIC_COLUMNS, TARGET_COLUMN]
    missing = [name for name in required_head if name not in header]
    if missing:
        raise ValueError(f"缺少字段 {missing}：{path}")
    q_index = header.index(TARGET_COLUMN)
    static_columns = header[q_index + 1 :]
    if len(static_columns) != 27:
        raise ValueError(f"Q 后应有 27 个静态属性，实际为 {len(static_columns)}：{path}")
    selected = [DATE_COLUMN, *DYNAMIC_COLUMNS, TARGET_COLUMN, *static_columns]
    frame = pd.read_csv(path, usecols=selected, encoding="utf-8-sig")
    if frame.empty:
        raise ValueError(f"文件没有数据行：{path}")
    frame[DATE_COLUMN] = pd.to_datetime(frame[DATE_COLUMN], errors="raise")
    if frame[DATE_COLUMN].duplicated().any():
        raise ValueError(f"存在重复日期：{path}")
    frame = frame.sort_values(DATE_COLUMN).reset_index(drop=True)
    numeric = [*DYNAMIC_COLUMNS, TARGET_COLUMN, *static_columns]
    for name in numeric:
        frame[name] = pd.to_numeric(frame[name], errors="raise")
    frame[numeric] = frame[numeric].replace([np.inf, -np.inf], np.nan)
    for name in static_columns:
        finite = frame[name].dropna().to_numpy(dtype=float)
        if finite.size and not np.allclose(finite, finite[0], rtol=1e-5, atol=1e-6):
            raise ValueError(f"静态属性 {name} 随时间变化：{path}")
    frame[DATE_COLUMN] = frame[DATE_COLUMN].dt.strftime("%Y-%m-%d")
    return frame[selected]


def write_csv_atomically(frame: pd.DataFrame, output_file: Path) -> None:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        prefix=f".{output_file.stem}_", suffix=".tmp", dir=output_file.parent
    )
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        frame.to_csv(temporary, index=False, encoding="utf-8-sig")
        os.replace(temporary, output_file)
    finally:
        temporary.unlink(missing_ok=True)


def _selected_basin_ids(folds_file: Path) -> List[str]:
    if not folds_file.is_file():
        raise FileNotFoundError(f"十折文件不存在：{folds_file}")
    table = pd.read_csv(folds_file, dtype={"basin_id": str}, encoding="utf-8-sig")
    if not {"basin_id", "fold"}.issubset(table.columns):
        raise ValueError("十折文件必须包含 basin_id 和 fold")
    basin_ids = table["basin_id"].str.strip().str.zfill(8)
    if basin_ids.duplicated().any() or len(basin_ids) != 531:
        raise ValueError(
            f"本实验要求 531 个不重复流域，十折文件实际为 {len(basin_ids)} 行"
        )
    if set(pd.to_numeric(table["fold"], errors="raise").astype(int)) != set(range(1, 11)):
        raise ValueError("十折文件必须包含 fold 1..10")
    return basin_ids.tolist()


def run(camels_dir: Path, output_dir: Path, folds_file: Path) -> int:
    files = index_csv_files(camels_dir)
    selected_ids = _selected_basin_ids(folds_file)
    missing = [basin_id for basin_id in selected_ids if basin_id not in files]
    if missing:
        raise ValueError(f"531 流域名单中有原始文件缺失：{missing[:10]}")
    successes: List[Tuple[str, int]] = []
    failures: List[Tuple[str, str]] = []
    for number, basin_id in enumerate(selected_ids, start=1):
        path = files[basin_id]
        try:
            frame = read_camels_basin(path)
            write_csv_atomically(frame, Path(output_dir) / f"{basin_id}.csv")
            successes.append((basin_id, len(frame)))
        except Exception as error:
            failures.append((basin_id, str(error)))
            print(f"[失败] {basin_id}: {error}", file=sys.stderr)
        if number % 25 == 0 or number == len(selected_ids):
            print(f"[预处理] {number}/{len(selected_ids)} 流域")
    print(f"处理结束：成功 {len(successes)}，失败 {len(failures)}；输出：{Path(output_dir).resolve()}")
    if failures:
        for basin_id, reason in failures:
            print(f"  - {basin_id}: {reason}", file=sys.stderr)
        return 1
    return 0


def main() -> int:
    args = parse_args()
    try:
        return run(args.camels_dir, args.output_dir, args.folds_file)
    except (FileNotFoundError, ValueError, OSError, pd.errors.ParserError) as error:
        print(f"错误：{error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
