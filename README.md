# Image colorization with a GAN

Adds color to grayscale photos. This is my own version of a project I first worked on with a team of six in CSE 151A at UC San Diego.

**Status:** a learning project. I haven't measured the quality of its output, so there is no score to report.

## How it works

- **Generator:** a U-Net takes a photo's lightness channel and predicts its two color channels (LAB color space).
- **Discriminator:** a convolutional network looks at patches of a photo and judges whether the colors are real.
- **Training:** the generator is scored on how well it fools the discriminator, plus how close its colors are to the original (L1 loss).
- **Tuning:** a Bayesian sweep in Weights & Biases searches learning rates, kernel size, network depth and loss weight.

## Data

The scripts expect these files in the project folder: `gray_scale.npy`, `ab1.npy`, `ab2.npy` and `ab3.npy`. They come from the [Image Colorization dataset](https://www.kaggle.com/datasets/shravankumar9892/image-colorization) on Kaggle.

## Run it

```bash
pip install torch numpy pandas wandb tqdm
python project.py
```

This logs in to Weights & Biases and starts a sweep. `project.ipynb` has the same work as a notebook.
