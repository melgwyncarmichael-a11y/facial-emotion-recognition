# Facial emotion recognition

Can a model tell a sad face from a neutral one better than I can? I trained four deep learning models to sort face photos into happy, sad, surprise or neutral, then took the same test as the best one.

**[See the results dashboard](https://melgwyncarmichael-a11y.github.io/facial-emotion-recognition/)**

## Results

- **Me against the model:** a draw, 44 of 50 each on the same sad and neutral faces. Only 2 mistakes were shared.
- **Test pictures:** the best model got 108 of 128 right (84.4%, macro F1 0.84). Half of its 20 mistakes swapped sad and neutral.
- **"Not sure":** when its top score is under 60%, the model gives no answer. On the validation pictures it then answers 81% of the time, and accuracy on those rises from 79% to 85%.

| Model | Validation accuracy | Validation macro F1 |
|---|---|---|
| Deeper CNN, from scratch | 78.8% | 0.782 |
| VGG16, pretrained | 76.9% | 0.760 |
| EfficientNet, pretrained | 75.1% | 0.745 |
| Simple CNN, from scratch | 73.2% | 0.724 |

## How it works

- The best macro F1 on the validation pictures wins. Only the winner is scored on the test pictures, once.
- Copies and near copies of validation or test pictures are left out of training.
- Class weights make up for having fewer surprise pictures.
- Every sentence in the dashboard is written from the numbers by fixed rules, in `emotion/headlines.py`.

| Where | What it does |
|---|---|
| `emotion/dataset.py` | Unpacks and checks the dataset, and finds duplicates |
| `emotion/models.py`, `emotion/train.py` | The four models and their training |
| `emotion/evaluate.py` | Picks the winner, scores it and measures its confidence |
| `emotion/predict.py` | Finds the face in a photo and predicts its expression |
| `emotion/challenge.py` | The blind test, person against model |
| `app.py`, `web/` | The dashboard: Flask, with plain HTML, CSS and JavaScript |
| `index.html` | The shared copy of the dashboard, holding summary figures only |

## Limits

- It reads an expression, not what someone feels. Do not use it for hiring, or to judge mental health, honesty or mood.
- The test set is small: one extra mistake moves accuracy by 0.8 points. Seven pictures are in both validation and test, which may flatter the score.
- Results by age, skin tone and gender have not been measured.
- It knows four expressions. Anything else comes back as one of them, or as "Not sure".

## Run it yourself

The photos and trained models are not included, so you need your own dataset: a zip with `train`, `validation` and `test` folders, each holding `happy`, `sad`, `surprise` and `neutral`. I used Python 3.12 on a Mac.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m emotion.dataset path/to/dataset.zip
.venv/bin/python -m emotion.train
.venv/bin/python -m emotion.evaluate
.venv/bin/python app.py
```

Then open http://localhost:8530. The dashboard answers only your own computer, and photos you try are never saved.

Run the tests with `.venv/bin/pytest -n 3`. They make their own small pictures, so they need no dataset.

## Licence and credits

The code is under the [MIT licence](LICENSE). Two parts made by others keep their own licences: the Figtree font (SIL Open Font License) and the YuNet face detector (MIT). Those are in `web/fonts` and `emotion/assets`.
