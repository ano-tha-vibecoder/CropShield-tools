"""
zip_and_upload_to_drive.py

Zips the rebuilt dataset_classification_grouped folder and uploads it to Google
Drive via the Drive API (no Google Drive for Desktop / sync folder
needed).

ONE-TIME SETUP (skip if already done)
----------------------------------------
1. pip install PyDrive2
2. Go to https://console.cloud.google.com/ -> create or select a project.
3. "APIs & Services" -> "Library" -> enable "Google Drive API".
4. "APIs & Services" -> "Credentials" -> "Create Credentials" ->
   "OAuth client ID" -> Application type "Desktop app" -> Create.
5. Download the resulting JSON and save it as client_secrets.json in the
   SAME folder as this script (PyDrive2 looks for that exact filename
   there by default).

FIRST RUN: opens a browser window asking you to log into the Google
account that owns the target Drive and approve access. After approving,
PyDrive2 saves a token to mycreds.txt next to this script -- every run
after that is silent (no browser), until the token is revoked or expires,
in which case it just reopens the browser once more.

WHAT THIS SCRIPT DOES
----------------------
1. Zips DATASET_PATH into a local .zip (deleting any stale local zip
   from a previous run first, so you're never silently uploading an old
   one if a run fails partway).
2. Uploads it into a Drive folder named DRIVE_FOLDER_NAME (created
   automatically the first time, in your Drive root).
3. If a file with the same name already exists in that folder, its
   content is UPDATED in place (same file ID, same link) rather than
   creating a duplicate copy on every run.

This lands the file at the same Drive location train_model_colab.py's
DRIVE_ZIP_PATH already expects ("MyDrive/CropShield/dataset_classification_grouped.zip")
-- no changes needed there if DRIVE_FOLDER_NAME below is left as "CropShield".
"""

import shutil
import sys
from pathlib import Path

from pydrive2.auth import GoogleAuth
from pydrive2.drive import GoogleDrive

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

DATASET_PATH = Path(r"C:\Users\Certified_loner\Desktop\projects\CropShield\CropShield Data\dataset_classification_grouped")
ZIP_PATH = DATASET_PATH.with_suffix(".zip")  # ...\dataset_classification_grouped.zip

DRIVE_FOLDER_NAME = "CropShield"


def make_zip() -> Path:
    if not DATASET_PATH.exists():
        sys.exit(f"DATASET_PATH does not exist: {DATASET_PATH}. Run build_dataset.py first.")

    if ZIP_PATH.exists():
        print(f"Removing stale local zip: {ZIP_PATH}")
        ZIP_PATH.unlink()

    print(f"Zipping {DATASET_PATH} ...")
    archive_path = shutil.make_archive(
        base_name=str(DATASET_PATH),  # shutil appends .zip itself
        format="zip",
        root_dir=str(DATASET_PATH.parent),
        base_dir=DATASET_PATH.name,
    )
    size_mb = Path(archive_path).stat().st_size / (1024 * 1024)
    print(f"Zipped: {archive_path} ({size_mb:.1f} MB)")
    return Path(archive_path)


def get_drive() -> GoogleDrive:
    gauth = GoogleAuth()
    gauth.LoadCredentialsFile("mycreds.txt")
    if gauth.credentials is None:
        gauth.LocalWebserverAuth()  # first run only -- opens a browser
    elif gauth.access_token_expired:
        gauth.Refresh()
    else:
        gauth.Authorize()
    gauth.SaveCredentialsFile("mycreds.txt")
    return GoogleDrive(gauth)


def get_or_create_folder(drive: GoogleDrive, name: str) -> str:
    query = f"title='{name}' and mimeType='application/vnd.google-apps.folder' and trashed=false"
    matches = drive.ListFile({"q": query}).GetList()
    if matches:
        return matches[0]["id"]
    folder = drive.CreateFile({"title": name, "mimeType": "application/vnd.google-apps.folder"})
    folder.Upload()
    print(f"Created Drive folder '{name}'")
    return folder["id"]


def upload(drive: GoogleDrive, folder_id: str, zip_path: Path):
    query = f"title='{zip_path.name}' and '{folder_id}' in parents and trashed=false"
    existing = drive.ListFile({"q": query}).GetList()

    if existing:
        gfile = existing[0]
        print(f"Found existing '{zip_path.name}' in Drive -- updating it in place (same link).")
    else:
        gfile = drive.CreateFile({"title": zip_path.name, "parents": [{"id": folder_id}]})
        print("No existing file found in that folder -- creating new upload.")

    gfile.SetContentFile(str(zip_path))
    gfile.Upload()
    print(f"Upload complete. Drive file ID: {gfile['id']}")


def main():
    zip_path = make_zip()
    drive = get_drive()
    folder_id = get_or_create_folder(drive, DRIVE_FOLDER_NAME)
    upload(drive, folder_id, zip_path)


if __name__ == "__main__":
    main()
