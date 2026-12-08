# Data sample

The full `data/` folder is about 5 GB, which is too large to submit. This folder holds a small subset of each dataset with the same folder layout as `data/`. It also holds the complete index files, which list every image in every split. `scripts/make_data_sample.py` builds this folder from `data/`, and the `prepare_*.py` scripts rebuild the full `data/` folder (see the main README).

| Folder | What is in it |
|---|---|
| `cifake/test_sample.npz` | 100 real and 100 AI-generated test images from CIFAKE (`x`: 200 x 32 x 32 x 3 uint8; `y`: 1 = AI, 0 = real) |
| `genimage/train`, `genimage/val` | 10 + 10 and 5 + 5 real/fake images from the SD v1.4 training and validation splits |
| `genimage/test/<generator>/{real,fake}` | 5 real and 5 fake test images for each of the 8 generators |
| `iffi/test/<filter>/` | 3 test photos, each shown under all 17 classes (16 filters plus the original) |
| `edits/test/` and `edits/labels_sample.csv` | 2 test photos, each with its 12 edited versions, and their edit-strength labels |
| `index/iffi/split.csv` | train/val/test split for all 10,200 IFFI images |
| `index/edits/labels.csv` | edit labels for all 24,000 edited images |
| `index/genimage/**/_sources.tsv` | for every GenImage image we kept, the original file it came from |
| `index/edit_sources/_sources.tsv` | the original GenImage photos used to make the edit dataset |

All GenImage and IFFI images were already resized and center-cropped to 256 x 256 and saved as JPEG at quality 95, the same as in `data/`.

The sample is enough to try the web app or the command-line analyzer, for example:

```bash
.venv/bin/python scripts/analyze_image.py data_sample/genimage/test/stable_diffusion_v_1_4/fake/stable_diffusion_v_1_4_fake_00000.jpg
```

That image comes from the generator the detectors were trained on, and both detectors call it AI-generated (probability above 0.99). Images from the other generators show the weakness discussed in the report: on `genimage/test/Midjourney/fake/Midjourney_fake_00000.jpg` the two detectors disagree and the app answers "uncertain".

It is not enough to retrain the models or reproduce the numbers in the report. That needs the full datasets.
