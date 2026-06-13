import shutil
import sys
from pathlib import Path

import kagglehub


def main():
    dataset_folder = Path("dataset")
    dataset_folder.mkdir(exist_ok=True)

    try:
        # Download the Kaggle competition files
        path = kagglehub.competition_download(
            "house-prices-advanced-regression-techniques"
        )
    except Exception as error:
        print("Dataset download failed.")
        print("Please check your Kaggle login/API setup and internet connection.")
        print("Error:", error)
        sys.exit(1)

    download_path = Path(path)
    train_files = list(download_path.rglob("train.csv"))

    if not train_files:
        print("train.csv was not found in the downloaded files.")
        print("Downloaded path:", download_path)
        sys.exit(1)

    source_file = train_files[0]
    destination_file = dataset_folder / "train.csv"

    shutil.copy(source_file, destination_file)

    print("Dataset downloaded successfully.")
    print("train.csv saved to:", destination_file)


if __name__ == "__main__":
    main()
