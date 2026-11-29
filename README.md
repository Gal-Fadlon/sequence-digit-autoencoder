# Reading a handwritten digit one row at a time

## The problem

Take one MNIST image, reveal it in scan order, and ask a recurrent model to do two things. It must reproduce all 784 grayscale intensities and predict the digit's identity after the last step. Repeat the experiment with one pixel per step. The underlying image stays identical, but the length of the sequence grows from 28 to 784 and the width of each observation shrinks from 28 to one.

For a conventional image classifier, all rows are visible together. In this experiment, a model that has just read one row can retain information about earlier rows only in its recurrent state. At the last step it must emit a single class prediction. At the same time a second output stream has to reconstruct the complete image in its original order. The data provide two kinds of supervision for the same scan, one local to every pixel and one global to the digit.

The two layouts are deliberately built from the same 28 × 28 inputs. In the row-wise case, horizontal neighbors arrive together and vertical structure unfolds across 28 steps. In the pixel-wise case, even a horizontal stroke arrives one intensity at a time. Scanning the last pixel of one row and the first pixel of the next also makes those positions adjacent in time despite their separation across the image. Changing the reshape therefore changes which spatial relationships the model can use within one step.

## Dual-branch LSTM architecture

![Row-wise and pixel-wise reshaping, two independently parameterized LSTM branches, and the different readouts for reconstruction and recognition](assets/architecture.svg)

## What each branch has to remember

The PyTorch model reshapes a batch into **batch × time × width**. Two independent encoder–decoder pairs receive that sequence. In each pair an 8-unit LSTM emits a hidden vector **at every step**. A second LSTM consumes that vector sequence and emits one width-sized vector per step.

The reconstruction branch reshapes all decoder outputs back into an image and compares each normalized pixel with its target. The recognition branch keeps only the **final** decoder output. A width → width → 10 head with ReLU produces the class logits. Training uses Adam at 0.01 with clipped gradients, and averages pixel MSE and class cross entropy. [Model](src/model.py) · [Training and evaluation](src/train.py)

### Tracing a batch of 128 images

| Tensor boundary | Row-wise input | Pixel-wise input |
| --- | --- | --- |
| Input sequence | 128 × 28 × 28 | 128 × 784 × 1 |
| Hidden sequence from either encoder | 128 × 28 × 8 | 128 × 784 × 8 |
| Sequence from its decoder | 128 × 28 × 28 | 128 × 784 × 1 |
| Final recognition readout before the head | 128 × 28 | 128 × 1 |
| Class logits | 128 × 10 | 128 × 10 |

Reshaping the reconstruction branch's full decoder sequence restores the pixel order directly. There is a loss contribution for each decoded pixel, including the bright strokes and the darker background. Classification uses one target per image. An early stroke has to influence the *final* recognition output if it is to affect the class decision. The equal-weight objective first averages pixel error and class cross entropy separately, so 784 supervised pixels do not automatically give reconstruction 784 times the weight of classification.

The preprocessing maps grayscale intensities from [0, 1] to [−1, 1]. The MSE printed by the runner is in those normalized units squared. An intensity difference of 0.1 on the original scale becomes a difference of 0.2 after normalization and contributes 0.04 to squared error. Accuracy is computed by counting the highest-logit class for each official test image, independent of this pixel scale.

## Two readouts, different outcomes

| Scan order | Steps × values per step | Inputs to the final classification head | Historical test accuracy |
| --- | ---: | ---: | ---: |
| One row at a time | 28 × 28 | 28 | ≈98% |
| One pixel at a time | 784 × 1 | 1 | ≈10–15% |

![Original and reconstructed sevens and twos from the pixel-wise experiment](assets/pixel-reconstructions.png)

The examples show why reconstruction quality alone is a poor proxy for recognition. The decoder can draw a recognizable seven or two by emitting intensities throughout the scan. Classification gets a single scalar after 784 steps. Sequence length and classifier input width change together, so the accuracy drop cannot be attributed to memory length alone.

![Ten-epoch learning curves for reconstruction and classification in the row-wise configuration](assets/training-curves.png)

The approximate accuracies and figures come from the original training runs. The commands below run both layouts with the same epoch budget and report official-test accuracy and per-pixel MSE after each epoch.

### What changes besides the length of the sequence?

The encoder hidden width stays at eight, but the decoder hidden width equals the input width. Counting the trainable tensors in the supplied model yields **5,472 parameters per recurrent branch and 1,102 in the head** for a row scan, totaling **12,046**. With a pixel scan the counts are **396 per branch and 22 in the head**, totaling **814**. The pixel-wise model therefore uses about fifteen times fewer trainable parameters while passing through 28 times as many sequence positions per image.

There is a second restriction at the very end. With width one, the head maps one scalar to one scalar, applies ReLU, then maps that scalar to ten logits. All ten final scores depend on the same scalar activation. With width 28 the head can combine a vector of features before making the ten-way choice. This architectural difference coexists with the harder long-range memory problem. A clean test of sequence length alone would hold decoder readout width and classifier capacity fixed while changing only the scan. The published comparison describes the behavior of the two complete implementations above.

The recognizable reconstructions and near-chance pixel-wise classification can thus both be genuine outcomes. A decoder emitting the current pixel receives feedback close to the observation that produced it. A classifier trying to distinguish two digits with similar final strokes has to preserve evidence from much earlier in the scan and express it through the narrow final readout.

## Run the comparison

Use Python 3.11. The first run downloads MNIST through torchvision.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/train.py --width 28 --epochs 10
python src/train.py --width 1 --epochs 10
```
