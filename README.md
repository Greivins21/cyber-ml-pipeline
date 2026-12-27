# Cyber-Inteligente

Project for Cyber Intelligence (MICAC): a cyber intelligence pipeline for phishing and malware.

![The shared training pipeline](docs/training-pipeline.png)

## Team

- Afonso Dionísio
- Greivin Sanchez
- Juan Luis Torres
- Robertas Berteška
- Emilija Baranauskaitė

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The datasets are not stored in git. Download them as described below.

## Domain 1 - Phishing

Dataset: [CIC-Trap4Phish 2025](https://www.unb.ca/cic/datasets/trap4phish2025.html)

**Get the data**

1. Open the dataset page & download datasets
2. In `Final CSV` folder download these files:
   - `Word/Word_All_features.csv`
   - `Excel/Excel_All_Features.csv`
   - `PDF/PDF_All_features.csv`
   - `HTML/HTML_All_Features.csv`
3. Put them in `data/trap4phish/`

The project uses only `HTML_All_Features.csv`. The other three files are not read.

## Domain 2 - Malware

Dataset: [CIC-AAGM2017 (Android Adware and General Malware)](https://www.unb.ca/cic/datasets/android-adware.html)

1,900 Android apps: 250 adware, 150 general malware and 1,500 benign. Each row is one network flow, with features from ISCXFlowMeter (the earlier name of CICFlowMeter).

**Get the data**

1. Open the dataset page and click "Download this dataset". It opens this page: <http://cicresearch.ca/CICDataset/CICAndAdGMal2017/>
2. Fill in the form. Then you see the file list.
3. Download `AndroidAdware2017.zip`. You don't need the `.pcap` files.
4. Unzip it and put the one CSV file in `data/aagm2017/`:

   ```text
   data/aagm2017/TotalFeatures-ISCXFlowMeter.csv
   ```

The file has a `calss` column (spelled this way in the dataset) with the values `benign`, `asware` (adware) and `GeneralMalware`. The project turns it into one label: benign or malicious.

## Run the notebooks

```bash
jupyter lab
```

Then open the notebook you need from the `notebooks/` folder:

- `01_phishing.ipynb` - Domain 1, phishing
- `02_malware.ipynb` - Domain 2, malware

## Deployment

The trained models can be deployed as an API with MLflow and FastAPI. It has three parts:

- `src/train.py` trains a model and saves it to MLflow.
- **MLflow** stores every trained model with its scores and marks one as `best`. It is needed so that we always know which model is in use and can go back to an older one. A new model becomes `best` only if it is at least as good as the current one.
- **FastAPI** (`src/api.py`) is the endpoint. It loads the `best` model, takes the features of one HTML page or one network flow, and answers whether it is malicious. It is needed so that an email gateway or a network sensor can ask the model for a decision.

![How the models are deployed](docs/deployment.png)

**Running it** on Docker:

Before you start: finish the Setup steps above, download the data, start Docker, and run the commands from the repository folder with the virtual environment active.

```bash
docker compose up -d --build
MLFLOW_TRACKING_URI=http://localhost:5000 python -m src.train phishing
docker compose restart api
```

1. Starts MLflow on port 5000 and the API on port 8000.
2. Trains the phishing model and saves it to MLflow. Use `malware` for Domain 2.
3. Makes the API load the new model.

**Using it**

- <http://localhost:5000> shows the training runs and the saved models.
- <http://localhost:8000/docs> lets you try the API in the browser.
- `POST /score/phishing` takes the features of one page as JSON and answers with the score, the threshold and whether it is an alert.
