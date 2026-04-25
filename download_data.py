"""Download the Medical MNIST dataset for local use.

Supports two download methods:

1. **Google Drive** (via ``gdown``) — uses a shared folder/file ID.
2. **Kaggle CLI** — uses ``kaggle datasets download``.

After download the dataset is extracted into ``data/raw/`` with the
expected folder structure::

    data/raw/
    ├── AbdomenCT/
    ├── BreastMRI/
    ├── CXR/
    ├── ChestCT/
    ├── Hand/
    └── HeadCT/

Usage examples::

    # Download from Google Drive (default)
    python download_data.py --method gdrive

    # Download from Kaggle
    python download_data.py --method kaggle

    # Custom output directory
    python download_data.py --output-dir /path/to/data/raw
"""

import argparse
import pathlib
import subprocess
import sys
import zipfile
from typing import List, Optional

# Google Drive folder ID extracted from the shared link
GDRIVE_FOLDER_ID: str = "1tGh4B1oM3dRjTiFc12BPY3GMi3shu3Tf"

# Kaggle dataset identifier
KAGGLE_DATASET: str = "andrewmvd/medical-mnist"

# Default output directory (relative to project root)
DEFAULT_OUTPUT_DIR: str = str(
    pathlib.Path(__file__).resolve().parent / "data" / "raw"
)


def download_from_gdrive(output_dir: pathlib.Path) -> None:
    """Download the Medical MNIST dataset from Google Drive using ``gdown``.

    Args:
        output_dir: Directory to extract the dataset into.

    Raises:
        RuntimeError: If ``gdown`` is not installed.
    """
    try:
        import gdown  # noqa: F401
    except ImportError:
        print("ERROR: gdown is not installed. Run: pip install gdown")
        sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)
    zip_path: pathlib.Path = output_dir / "medical_mnist.zip"

    print(f"Downloading from Google Drive folder {GDRIVE_FOLDER_ID} ...")
    gdown.download_folder(
        id=GDRIVE_FOLDER_ID,
        output=str(output_dir),
        quiet=False,
    )
    print(f"Dataset saved to {output_dir}")

    # If a zip was downloaded, extract it
    if zip_path.exists():
        print(f"Extracting {zip_path} ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(output_dir)
        zip_path.unlink()
        print("Extraction complete.")


def download_from_kaggle(output_dir: pathlib.Path) -> None:
    """Download the Medical MNIST dataset via the Kaggle CLI.

    Requires the ``kaggle`` package and a valid ``~/.kaggle/kaggle.json``
    API token.

    Args:
        output_dir: Directory to extract the dataset into.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {KAGGLE_DATASET} via Kaggle CLI ...")
    subprocess.run(
        [
            sys.executable, "-m", "kaggle", "datasets", "download",
            "-d", KAGGLE_DATASET,
            "-p", str(output_dir),
            "--unzip",
        ],
        check=True,
    )
    print(f"Dataset extracted to {output_dir}")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Argument list.  Defaults to ``sys.argv[1:]``.

    Returns:
        Parsed ``argparse.Namespace``.
    """
    parser = argparse.ArgumentParser(
        description="Download the Medical MNIST dataset",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--method",
        choices=["gdrive", "kaggle"],
        default="gdrive",
        help="Download source.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to save/extract the dataset.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    """Entry point for the dataset download script.

    Args:
        argv: CLI argument list.
    """
    args: argparse.Namespace = parse_args(argv)
    output_dir: pathlib.Path = pathlib.Path(args.output_dir)

    if args.method == "gdrive":
        download_from_gdrive(output_dir)
    else:
        download_from_kaggle(output_dir)

    # Verify
    expected_classes = ["AbdomenCT", "BreastMRI", "CXR", "ChestCT", "Hand", "HeadCT"]
    missing = [c for c in expected_classes if not (output_dir / c).is_dir()]
    if missing:
        print(f"WARNING: Missing class folders: {missing}")
        print("The dataset may be nested inside a sub-directory. "
              "Please move the class folders directly under:")
        print(f"  {output_dir}")
    else:
        print("All 6 class folders found. Ready to train!")


if __name__ == "__main__":
    main()
