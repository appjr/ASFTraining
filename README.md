# Black-and-White Satellite Image Classification — Training Material

A complete, runnable teaching project that trains a deep-learning model to
classify **black-and-white (grayscale) satellite images** into land-cover
classes, then **identifies new, unseen images**. Built with **PyTorch**.

It uses **EuroSAT** — ~27,000 real **Sentinel-2** satellite patches with 10
land-cover labels — which downloads automatically with **no account required**.
The images are converted to black & white, so the network is a simple
single-channel CNN. Unlike radar (SAR), these optical images are **recognizable**:
you can see forests, rivers, fields and city blocks by eye.

> Classes: `AnnualCrop · Forest · HerbaceousVegetation · Highway · Industrial ·
> Pasture · PermanentCrop · Residential · River · SeaLake`

---

## What's inside

```
ASF_Classification/
├── README.md
├── requirements.txt
├── build_notebook.py                 # regenerates the modular teaching notebook
├── build_colab_notebook.py           # regenerates the self-contained Colab notebook
├── notebooks/
│   ├── Satellite_Image_Classification.ipynb   # modular workshop (uses src/)
│   └── Satellite_Classification_Colab.ipynb   # ← self-contained, runs on Colab
├── src/
│   ├── eurosat.py      # download EuroSAT + build the grayscale train/val split
│   ├── dataset.py      # PyTorch Dataset / DataLoader (1-channel, auto-normalised)
│   ├── model.py        # SatCNN — a small CNN
│   ├── train.py        # training loop, checkpointing, curves
│   ├── predict.py      # classify new images (folder or single file)
│   └── utils.py        # seeding, device, metrics, plotting
├── data/               # generated on first run (train/ val/ new_samples/)
├── raw/                # the downloaded EuroSAT archive + extracted images
└── models/             # saved weights + training history
```

## Run on Google Colab (no setup)

Open [`notebooks/Satellite_Classification_Colab.ipynb`](notebooks/Satellite_Classification_Colab.ipynb)
in [Google Colab](https://colab.research.google.com/) (File ▸ Upload notebook),
then **Runtime ▸ Run all**. It is fully self-contained — no `src/` package, no
local files: it downloads EuroSAT itself and inlines all the code. A GPU is
optional (Runtime ▸ Change runtime type ▸ GPU).

## Quick start (local)

```bash
# 1. Install dependencies (a virtualenv is recommended)
pip install -r requirements.txt

# 2a. Run the workshop notebook (recommended — full narrative + plots)
jupyter notebook notebooks/Satellite_Image_Classification.ipynb

# 2b. ...or run it straight from the command line:
python -m src.train                      # downloads EuroSAT, trains, saves models/sat_cnn.pt
python -m src.predict data/new_samples   # classify new, unseen images
```

Example output of the prediction step:

```
Forest_00__true-Forest.png       -> Forest       (conf 0.75)  OK
Industrial_00__true-Industrial.png -> Industrial (conf 0.92)  OK
SeaLake_00__true-SeaLake.png     -> SeaLake      (conf 0.84)  OK
River_01__true-River.png         -> AnnualCrop   (conf 0.62)  X (true=River)
```

## How it works (the teaching arc)

1. **Get real data.** `src/eurosat.py` downloads EuroSAT (~90 MB, Zenodo) and
   converts the patches to **grayscale** PNGs in `data/train|val/<class>/`.
2. **Look at it.** The notebook shows one sample per class — recognizable land cover.
3. **CNN.** `[Conv→BN→ReLU→MaxPool]×3 → pool → dropout → linear`, with
   `in_channels=1` because the images are black & white (`src/model.py`).
4. **Train & evaluate.** Cross-entropy + Adam; loss/accuracy curves and a
   confusion matrix (`src/train.py`, `src/utils.py`).
5. **Identify new images.** Top class + confidence per image (`src/predict.py`).

Typical result: **~70–80% validation accuracy** across all 10 classes with the
tiny CNN on grayscale 64×64 images. That's honest — production land-cover models
use colour/multispectral bands (EuroSAT also ships a 13-band version) and reach
~95%+. The confusion matrix shows where grayscale struggles (e.g. the three
vegetation classes, or River vs Highway).

## Make it your own

- **Bigger / more accurate.** Raise `per_class` in `eurosat.ensure(...)` toward
  the full ~2,500 per class, train more epochs, or use transfer learning.
- **Use colour.** Load RGB and set `in_channels=3` for a real accuracy jump.
- **Fewer classes.** `eurosat.prepare(classes=["Forest","River","Residential",
  "SeaLake"])` focuses on a handful of visually distinct categories.

## Notes

- Reproducible via fixed seeds (`src/utils.set_seed`). Runs on CPU, CUDA, or
  Apple-Silicon MPS automatically.
- Normalisation (mean/std) is **measured from the data** and stored in the model
  checkpoint, so training and inference always match — no manual constants.
- `build_notebook.py` regenerates the notebook; re-execute it with
  `jupyter nbconvert --execute` to refresh the embedded outputs.
