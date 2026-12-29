# Manuscript Script Classifier (Tamil vs Sanskrit)

A PyTorch CNN + BiLSTM model that looks at a manuscript word image and identifies whether it is **Tamil** or **Sanskrit**.

> **Correction:** earlier versions of this README called this project an OCR system. It does not transcribe text. The training labels are the two dataset categories (`tamil_words`, `sanskrit_words`), and the model outputs one of those names. The repository name, the model card and the CER/WER plots still use the earlier OCR wording.

## Result

About **98.5 %** of evaluated images get exactly the right label (98.49 % in the [model card](MODEL_CARD.md)).

![Sample predictions](plots/sample_predictions.png)

The CER and WER values in the plots compare the predicted *category name* with the true one. They do not measure how well text is read.

## Data

246,658 word images from the public [Manuscripts Language Classification](https://www.kaggle.com/datasets/adityamukati/manuscripts-language-classification) dataset (AncientScriptNet) by Aditya Mukati and team:

| Category | Images |
|---|---|
| `sanskrit_words` | 120,397 |
| `tamil_words` | 126,261 |

## Model

| | |
|---|---|
| Input | Grayscale image, 64 × 256 |
| Features | 6 convolution layers with max pooling |
| Sequence model | 2-layer bidirectional LSTM, hidden size 256 |
| Output | CTC decoding that spells out the category name |
| Parameters | 10,808,591 |
| Training | Adam, learning rate 0.001, 12 epochs (best: epoch 9) |
| Inference time | 6.44 ms per image |

The CTC setup comes from the original OCR design. For two classes, a plain CNN with a softmax output would be simpler and is the natural baseline to compare with.

![Training history](plots/training_history.png)

## Use it

The weights and `inference.py` are on [Hugging Face](https://huggingface.co/cosmicshubham/ancient-manuscript-ocr).

```bash
pip install torch torchvision pillow huggingface_hub
hf download cosmicshubham/ancient-manuscript-ocr best_model.pth inference.py --local-dir .
```

```python
from inference import load_model, recognize_text

model, idx_to_char = load_model("best_model.pth")
print(recognize_text("word.jpg", model, idx_to_char))  # "tamil_words" or "sanskrit_words"
```

## Limitations

- It knows two categories only and will give a meaningless answer for any other script.
- The training code and the train/test split are not in this repository. If words from the same book are in both parts, the accuracy on unseen books could be lower.
- The words come from scanned books in the Digital Library of India, so results on other kinds of manuscripts are unknown.

## License

Code: MIT, see [LICENSE](LICENSE).

## Author

Shubham Kumar ([@CosmicShubham1](https://github.com/CosmicShubham1))
