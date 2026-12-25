# COVID-19 Detection from Chest X-rays

Classifies a chest X-ray as **COVID**, **Lung_Opacity**, **Normal** or **Viral Pneumonia** using transfer learning (InceptionV3, TensorFlow/Keras), with a Streamlit web app.

> This is a learning project, not a medical device. Do not use it to make health decisions.

## Setup

Needs Python 3.9 to 3.13.

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Get the data

Download the [COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database/data) from Kaggle and arrange it like this. Only `images/` is used; masks are ignored.

```
data/
  COVID/images/
  Lung_Opacity/images/
  Normal/images/
  Viral Pneumonia/images/
```

## Use

```powershell
python src/train_model.py               # saves models/covid_classifier.keras
python src/evaluate_model.py            # test-set report in reports/
python src/predict_single.py xray.png   # classify one image
streamlit run webapp/app.py             # web app
```

Training downloads the ImageNet weights on first run and can take many hours without a GPU. No trained model is included in this repository.

## How it works

- InceptionV3 pretrained on ImageNet, frozen, with a small classification head
- 299x299 input
- 70 / 15 / 15 train, validation and test split, stratified by class
- Class weights to offset the uneven class sizes
- Augmentation on training images only

## Limitations

- The split is by image; the same patient could appear in more than one part.
- The dataset is assembled from several sources, so the model may learn differences between sources rather than disease. Treat accuracy figures with caution.

## License

For educational and research purposes only.
