"""Download and extract the official SeaTurtleID2022 Kaggle archive (version 4)."""

from pathlib import Path
import subprocess
import zipfile


ROOT = Path(__file__).resolve().parents[1]
URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "wildlifedatasets/seaturtleid2022?datasetVersionNumber=4"
)


def main():
    """Download and unpack SeaTurtleID2022 if it is not already present."""
    data_dir = ROOT / "data/raw"
    data_dir.mkdir(parents=True, exist_ok=True)
    archive = data_dir / "SeaTurtleID2022.zip"
    destination = data_dir / "SeaTurtleID2022"
    if not archive.exists():
        temporary = archive.with_suffix(".zip.part")
        subprocess.run(
            ["curl", "-fL", "--retry", "3", URL, "-o", str(temporary)],
            check=True,
        )
        temporary.replace(archive)
    with zipfile.ZipFile(archive) as dataset:
        # Reject archive paths that would escape the intended data directory.
        for member in dataset.infolist():
            target = (destination / member.filename).resolve()
            if not target.is_relative_to(destination.resolve()):
                raise ValueError(f"Unsafe archive path: {member.filename}")
        print(f"Extracting {len(dataset.infolist())} entries to {destination}")
        dataset.extractall(destination)
    print("Dataset ready.")


if __name__ == "__main__":
    main()
