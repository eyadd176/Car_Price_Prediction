# Egyptian used car price estimator

Estimate a seller's asking price in Egyptian pounds (EGP) from brand, model, year, mileage, transmission and fuel type. The Streamlit app uses an XGBoost model trained on Egyptian listings from **August 2026**. It runs with the included model and dropdown data.

## Run the app

Use Python 3.13. Open a terminal in the folder containing `App.py` and create a virtual environment.

```sh
python -m venv .venv
```

Activate it with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS or Linux. Then run

```sh
python -m pip install -r requirements.txt
python -m streamlit run App.py
```

Open the local URL printed by Streamlit. For example, select **Toyota Corolla**, **2021**, **Automatic**, **Petrol** and **100,000 km**. The included model estimates **1,034,181 EGP**. Change the mileage to see how the estimate responds.

The dropdowns show combinations found in training. The listing count excludes mileage. A low count means there are few examples for that configuration. The estimate can be less reliable at unusual mileage values or for rare cars. Vehicle condition, trim and accident history can affect the final sale price.

## Data and training

[Egypt Used Cars Until Aug 2026](https://www.kaggle.com/datasets/horiaradwan/egypt-used-cars-until-aug-2026) by **horiaradwan** contains 24,857 ads from Hatla2ee, ContactCars and Dubizzle Egypt. The raw CSV stays local. You only need it to retrain the model.

1. Download version 1 of the dataset and extract `egypt_used_cars.csv` beside [proj.ipynb](proj.ipynb).
2. In the same environment, run `python -m pip install jupyterlab`, then `python -m jupyterlab proj.ipynb`. You can also open the notebook in VS Code with the same Python environment.
3. Restart the kernel and run all cells. The last cells regenerate the evaluation charts, `car_price.json` and `car_options.csv`. Restart Streamlit after retraining.

The notebook retains 23,667 listings after filtering incomplete records, duplicate rows and values outside the study limits. It uses 18,933 for training and 4,734 for testing. Linear regression uses one-hot encoding and standardized numeric inputs. XGBoost uses categorical inputs and learns log prices. The app converts predictions back to EGP.

## Results

Two grouped validation splits within the training data compare three XGBoost configurations. Cars matching on brand, model, year and mileage stay together within each validation split. The best mean validation MAE was **150,245 EGP** with 400 trees, maximum depth 4 and learning rate 0.08.

| Model | Test MAE (EGP) | Test RMSE (EGP) | Test R² |
| --- | ---: | ---: | ---: |
| Linear regression | 309,901 | 710,481 | 0.821 |
| XGBoost | 140,751 | 571,456 | 0.884 |

![Mean absolute asking-price error for the two models](model_comparison.png)

Mean absolute error (MAE) is the average size of a prediction error in pounds. XGBoost reduced it by about 55% relative to linear regression. RMSE gives larger errors more weight. The [predicted versus advertised prices plot](xgboost_predictions.png) shows several large misses for expensive vehicles.

Some ads may appear on more than one marketplace. Restricting the random test set to 3,618 listings without a matching training key raised XGBoost MAE to **152,559 EGP**. Distinct cars can share a key, so this is an approximate check.
