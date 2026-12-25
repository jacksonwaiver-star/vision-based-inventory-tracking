# Upper-clothing segmentation

`object_segmentation.py` runs SegFormer B2 and keeps only pixels labeled
`Upper-clothes`. All matching regions share one mask, even when several
people appear in the photo. The script does not identify individual garments.

From the repository root, install the dependencies listed in
`requirements.txt` and process the photos directly inside `local_images/`.

```powershell
python -m pip install -r ml/requirements.txt
python ml/object_segmentation.py --input local_images
```

Each photo gets a folder under `local_images/segmented/<original filename>/`
containing `mask.png`, `overlay.png`, and `result.json`. The script also
saves a transparent `shirt.png` crop when the mask covers at least 0.5% of
the image by default.

See the [segmentation guide](../docs/object_segmentation.md) for device
selection, model licensing, and single-photo inference.
