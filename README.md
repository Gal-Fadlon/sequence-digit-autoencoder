# Reading digits one row at a time

How much of a handwritten digit can a recurrent model remember after the last pixel? This PyTorch experiment asks the same model family to reconstruct a digit and identify it. Changing the input from 28 rows to 784 individual pixels preserves the image content while increasing the distance over which the model must remember earlier strokes.

![Loss and accuracy over ten epochs for the row-wise recurrent model](assets/training-curves.png)

## Experiment

Each grayscale MNIST image is scaled to [−1, 1]. Two independent encoder–decoder LSTM branches read the same sequence. The first predicts the original intensities at every step. The second passes its final decoder output through a two-layer classifier. Adam optimizes an equal-weight sum of pixel mean squared error and ten-class cross entropy.

| Input layout | Sequence length | Reported digit accuracy |
| --- | ---: | ---: |
| 28 values per row | 28 | ≈98% |
| One pixel per step | 784 | ≈10–15% |

The pixel-wise run could still reproduce recognizable strokes while its classification accuracy stayed near chance. Two things change in this comparison. The sequence becomes longer, and the classifier receives a one-dimensional final decoder output instead of 28 features. The experiment does not isolate their individual effects.

## Run the comparison

Use Python 3.11. The first run downloads MNIST. Each epoch prints test accuracy and mean squared error per normalized pixel. The table and figure are from the original experiments.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/train.py --width 28 --epochs 10
python src/train.py --width 1 --epochs 10
```
