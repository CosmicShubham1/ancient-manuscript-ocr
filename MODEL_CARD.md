# Model card: Manuscript Script Classifier (Tamil vs Sanskrit)

## Description

A CNN + BiLSTM model with CTC decoding, written in PyTorch. It takes a manuscript word image and outputs its category: `tamil_words` or `sanskrit_words`.

It does **not** transcribe text. Earlier versions of this card described it as OCR, which was incorrect.

## Performance

- **Accuracy (exact label match):** 98.49%
- **Inference time:** 6.44 ms per image (155.39 images per second)

The earlier card also listed a CER of 0.61% and a WER of 1.51%. Those compare the predicted category name with the true one, so they do not measure text recognition.

## Model details

- **Parameters:** 10,808,591
- **Input:** grayscale image, 64 x 256 (H x W)
- **Output vocabulary:** 15 tokens: blank, unknown, underscore and the 12 letters needed to spell the two category names
- **Dataset:** [AncientScriptNet](https://www.kaggle.com/datasets/adityamukati/manuscripts-language-classification), 246,658 word images (120,397 Sanskrit, 126,261 Tamil)

## Training

- **Epochs:** 12 (best: epoch 9)
- **Optimizer:** Adam, learning rate 0.001
- **Loss:** CTC

## Limitations

- Only two categories. Any other script gives a meaningless answer.
- The training code and the train/test split are not in this repository. If words from the same book are in both parts, accuracy on unseen books could be lower.

## Usage

The weights and `inference.py` are on [Hugging Face](https://huggingface.co/cosmicshubham/ancient-manuscript-ocr). See the [README](README.md) for a working example.

## Citation

```bibtex
@misc{manuscript-script-classifier-2026,
  title={Manuscript Script Classifier (Tamil vs Sanskrit)},
  author={Shubham Kumar},
  year={2026},
  url={https://github.com/CosmicShubham1/ancient-manuscript-ocr}
}
```

## Contact

Shubham Kumar, shubham24101@iiitnr.edu.in
