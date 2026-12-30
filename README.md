# KrishiRakshak
Detects crop leaf diseases from a photo (38 classes, 14 crops), estimates 3-day fungal risk from weather, and maps reported cases.

## Tech Stack
Python, PyTorch, timm (EfficientNet-B0 features), scikit-learn (logistic regression), Streamlit, Open-Meteo API

## Results
| Test set | Images | Accuracy | Macro F1 |
|---|---|---|---|
| Lab photos (PlantVillage) | 1140 | 94.4% | 0.944 |
| Field photos (PlantDoc) | 236 | 58.5% | 0.584 |

## Run Locally
Needs Python 3.12 or newer.
```bash
git clone https://github.com/harshKprj30/krishirakshak.git
cd krishirakshak
python -m venv .venv
.venv\Scripts\activate      # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Limitations
- Low accuracy on field photos: confirm results with an expert.
- Only trained classes are recognised; non-leaf photos can be mislabelled.
- The weather rule is not field validated.
- No login or push notifications.

## Retrain
Next to this folder, clone [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) as `d` and [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) as `doc`, then run `python train.py` from the project folder.
