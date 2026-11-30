"""Prepare the archived-format input and merged labels for physical refinement."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from analysis.stage03_flood_classification.plot_merged_k3_spatial_and_silhouette import read_assignments

MEMBERS = ("formal/regional/k04/assignments.csv", "formal/regional/k04/model.joblib")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dtw_output", type=Path, help="DTW output directory containing formal/")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    for member in MEMBERS:
        if not (args.dtw_output / member).is_file():
            parser.error(f"Missing {member} in {args.dtw_output}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    archive_path = args.output_dir / "dtw.zip"
    with ZipFile(archive_path, "w", compression=ZIP_DEFLATED) as archive:
        for member in MEMBERS:
            archive.write(args.dtw_output / member, member)

    assignments = read_assignments(archive_path)
    assignments["original_k4_cluster"] = assignments.pop("cluster")
    assignments.to_csv(args.output_dir / "merged_k3_event_assignments.csv", index=False)


if __name__ == "__main__":
    main()
