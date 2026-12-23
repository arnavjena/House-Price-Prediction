# How close is a house price estimate?

This assessment uses [545 house records](Housing_Dataset.csv) to predict a price from 12 details such as area, bedrooms and parking. The [notebook](Arnav%20Jena%20-%20Deccan_AI.ipynb) shows the comparison. The [Flask app](app.py) lets you try one house.

## How much did the model miss by?

The test used 109 houses. The other 436 were used for training. Lower average error is better.

| Estimate | Average absolute error |
| --- | ---: |
| Guess the training median for every house | 1,763,904 |
| Random forest with default settings | 1,025,824 |
| Random forest selected during training and used by the API | 1,030,289 |

Both models beat the single price guess. Trying more settings did little to help. The default forest was slightly closer on this sample.

The CSV comes with the project. Its original source, location, dates, area units and currency are unconfirmed. Treat the figures as a comparison within this file. A current market valuation would need local sales data.

## Run it locally

Use Python 3.12. For an open pull request, download the ZIP from its branch and open the extracted folder. To get the main branch after the change is merged, use these commands.

```bash
git clone https://github.com/arnavjena/House-Price-Prediction.git
cd House-Price-Prediction
```

Create an environment with `python -m venv .venv`. On Windows Command Prompt run `.venv\Scripts\activate.bat`. On macOS or Linux run `source .venv/bin/activate`.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python train.py
python app.py
```

Leave the server running. Open another terminal in this folder and send the [example house](example.json). In Windows PowerShell use `curl.exe` in place of `curl`.

```bash
curl -H "Content-Type: application/json" --data "@example.json" http://127.0.0.1:5000/predict
```

The example returned `{"predicted_price":7233692.75}`. This checks that the app runs. You can edit the example to try another house.

Send all 12 fields without the price. Use whole numbers for room counts, stories and parking. Parking can be zero. Use `yes` or `no` for amenities. Furnishing can be `furnished`, `semi-furnished` or `unfurnished`. The original numeric flag format also works. Missing or invalid fields return an error with status 400.

## How the model is fitted

[train.py](train.py) splits the rows before filling missing values or turning categories into numbers. The notebook compares 12 settings using five training folds. Each fold learns its own preparation steps. The original assessment already used the same test rows. This is a repeat of that split and still needs a check on fresh data.

The app fits the selected settings once at startup using the training rows. This small dataset makes that practical. The three old `.pkl` files remain for reference. The app and notebook never load or overwrite them.

To repeat the full search, install the notebook tools in the same environment and run all cells.

```bash
python -m pip install jupyterlab matplotlib
python -m jupyterlab "Arnav Jena - Deccan_AI.ipynb"
```

## Run the API in Docker

Stop the local server first to free port 5000. Then run the same example request against the container.

```bash
docker build -t house-prices .
docker run --rm -p 127.0.0.1:5000:5000 house-prices
```
