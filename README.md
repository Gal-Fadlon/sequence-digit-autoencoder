# Reading a handwritten digit one row at a time

Take one MNIST image, reveal it in scan order, and ask a recurrent model to do two things. It must reproduce all 784 grayscale intensities and predict the digit's identity after the last step. Repeat the experiment with one pixel per step. The underlying image stays identical, but the length of the sequence grows from 28 to 784 and the width of each observation shrinks from 28 to one.

![Row-wise and pixel-wise reshaping, two independently parameterized LSTM branches, and the different readouts for reconstruction and recognition](assets/architecture.svg)

## What each branch has to remember

The PyTorch model reshapes a batch into **batch × time × width**. Two independent encoder–decoder pairs receive that sequence. In each pair an 8-unit LSTM emits a hidden vector **at every step**. A second LSTM consumes that vector sequence and emits one width-sized vector per step.

The reconstruction branch reshapes all decoder outputs back into an image and compares each normalized pixel with its target. The recognition branch keeps only the **final** decoder output. A width → width → 10 head with ReLU produces the class logits. Training uses Adam at 0.01 with clipped gradients, and averages pixel MSE and class cross entropy. [Model](src/model.py) · [Training and evaluation](src/train.py)

## Two readouts, different outcomes

| Scan order | Steps × values per step | Inputs to the final classification head | Historical test accuracy |
| --- | ---: | ---: | ---: |
| One row at a time | 28 × 28 | 28 | ≈98% |
| One pixel at a time | 784 × 1 | 1 | ≈10–15% |

![Original and reconstructed sevens and twos from the pixel-wise experiment](assets/pixel-reconstructions.png)

The examples show why reconstruction quality alone is a poor proxy for recognition. The decoder can draw a recognizable seven or two by emitting intensities throughout the scan. Classification gets a single scalar after 784 steps. Sequence length and classifier input width change together, so the accuracy drop cannot be attributed to memory length alone.

![Ten-epoch learning curves for reconstruction and classification in the row-wise configuration](assets/training-curves.png)

The approximate accuracies and figures come from the original training runs. The commands below run both layouts with the same epoch budget and report official-test accuracy and per-pixel MSE after each epoch.

## Run the comparison

Use Python 3.11. The first run downloads MNIST through torchvision.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/train.py --width 28 --epochs 10
python src/train.py --width 1 --epochs 10
```
