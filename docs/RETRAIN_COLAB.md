# Retraining CropShield on Colab (grouped split)

Why: the shipped model was trained on a split where ~34% of val/test were
copies of training photos, so its 95.3% test accuracy is inflated. The
new split (`CropShield Data/dataset_classification_grouped`) leaks 0.1%.
Same model, same settings; only the data split changes.

Run name: `23class_128px_fullaug_grouped_v1` (already set in `train_model.py`).

## A. On your PC (about 15 minutes)

1. Close Android Studio, emulators and big browser sessions (the PC has
   little free memory).
2. Zip and upload the dataset to Google Drive. Run this from the `zipping`
   folder, because the Drive login files are looked up there:

   ```
   cd zipping
   python zip_and_upload_to_drive.py
   ```

   It creates `MyDrive/CropShield/dataset_classification_grouped.zip`.
   The first run opens a browser to approve Drive access.
3. Open drive.google.com, go to `My Drive/CropShield/` and drag in:
   - `train_model.py`
   - the whole `tools` folder

   (Replace older copies if Drive asks.)

## B. In Colab (about 1–3 hours, mostly waiting)

4. Go to colab.research.google.com → New notebook.
   Runtime → Change runtime type → **T4 GPU** → Save.
5. Cell 1, mount Drive and work in the CropShield folder:

   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   %cd /content/drive/MyDrive/CropShield
   ```

6. Cell 2, train:

   ```python
   %run train_model.py
   ```

   It unzips the dataset to Colab's own disk (`/content/CropShield Data`),
   trains phase 1 (head, up to 20 epochs) and phase 2 (fine-tune, up to
   35 epochs), then tests. Checkpoints and logs go to `models/` and
   `outputs/` on Drive, so they survive a disconnect.

   **If Colab disconnects:** reconnect, run Cell 1 again, open
   `train_model.py` (folder icon on the left → drive → MyDrive →
   CropShield), set `RESUME_PHASE1 = True` or `RESUME_PHASE2 = True` for
   the phase that was cut off, save, and run Cell 2 again. A finished
   phase is skipped automatically. Set the flag back to `False` afterwards.

7. Look at the result in
   `outputs/23class_128px_fullaug_grouped_v1/classification_report.txt`
   (also `confusion_matrix.png`, `training_results.png`).
   Expect overall accuracy to be **lower** than 95.3%: that is the honest
   number. Note bean_rust, maize_streak_virus and maize_leaf_blight_or_spot.

8. Cell 3, export to TFLite, check parity, calibrate the thresholds:

   ```python
   RUN = "23class_128px_fullaug_grouped_v1"
   DATA = "/content/CropShield Data/dataset_classification_grouped"
   !python tools/export_tflite.py --checkpoint models/{RUN}/cropshield_model_final.keras \
       --manifest outputs/{RUN}/run_manifest.txt --data "{DATA}" --out export_grouped/
   !python tools/parity_check.py --export export_grouped/ --data "{DATA}"
   !python tools/calibrate.py --export export_grouped/ --data "{DATA}" --variant fp16
   ```

   Read `export_grouped/parity_report.txt`: every check should say PASS.

9. Download the `export_grouped` folder from Drive
   (`My Drive/CropShield/export_grouped`, right-click → Download) and unzip
   it into the project as `CropShield/export_grouped/`.
   Do not overwrite `export/`: it belongs to the shipped model.

## C. Back on the PC

10. Tell Claude "the new export is in export_grouped". It will copy
    `cropshield_fp16.tflite` (as `model.tflite`), `labels.txt`,
    `model_meta.json` and `policy_config.json` into `app/assets/model/`,
    run the app tests and the golden-set check, and compare old vs new
    per-class accuracy before anything is committed.

## Notes

- Colab's free GPU time is limited per day; if the T4 is unavailable, try
  later rather than training on CPU.
- `train_model.py` refuses to silently resume or append: leave both
  `RESUME_*` flags `False` for a fresh run.
- Thresholds must be recalibrated for every new model (step 8); the
  current ones in the app belong to the old model.
