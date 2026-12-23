# Business Prediction Suite

Three supervised machine learning models for everyday business decisions, in one Streamlit app.

**Live demo: [zeeshan-business-prediction.streamlit.app](https://zeeshan-business-prediction.streamlit.app)**

![Complaint routing page](docs/complaints.png)

| Module | Question | Type | Result on later, unseen dates | Simple baseline |
|---|---|---|---|---|
| **No-shows** | Will this patient miss the appointment? | Classification | Calling the riskiest 20% catches **37%** of missed visits | 20% (random calls) |
| **Complaint routing** | Which department should handle this? | Text classification | **86%** accuracy | 25% (largest department) |
| **Sales forecast** | How much will we sell in the next 4 weeks? | Regression | **54%** error (WAPE) | 58% (4-week average) |

## Run it

Needs Python 3.13.

```bash
git clone https://github.com/Zeeshantariqpkn/business-prediction-suite.git
cd business-prediction-suite
pip install -r requirements.txt
streamlit run streamlit_app.py
```

The trained models are included, so there is nothing to download first.

## What I learned from each model

### Appointment no-shows
- **The headline score hides an easy pattern.** ROC AUC is 0.73 on all bookings, but 0.59 once same-day bookings are
  removed. Same-day patients almost always turn up. For visits booked ahead, this data gives only a weak signal.
- **Reminders look harmful until you look closer.** Patients who got an SMS missed *more* visits (28% against 17%).
  But SMS messages only went to visits booked days ahead, which are riskier anyway. Among visits booked 3 or more days
  ahead, the SMS group missed *fewer* (28% against 33%). This is Simpson's paradox.
- **Some columns were left out on purpose.** Welfare status and neighbourhood could rank people by poverty. SMS status
  is the action the clinic is trying to choose, so it cannot be an input.
- Random forest was chosen over logistic regression and gradient boosting, but the three were close.

### Complaint routing
- TF-IDF with logistic regression reaches a macro F1 of 0.84 across seven departments.
- **It knows when to ask for help.** With a 70% confidence limit, 79% of complaints are routed automatically at 94%
  accuracy, and the rest go to a person.
- Most mistakes are between credit reporting and debt collection, which often appear in the same complaint.
- Each prediction shows the words that drove it.

### Sales forecast
- One gradient boosting model learns from 200 products together. Sales are scaled by each product's recent average.
- The test repeats real use: at each step, train only on past weeks and forecast the next four.
- **The gain over a simple average is small**, and the forecast ran 20% low overall in the autumn test weeks. The
  average was 11% low. The model aims for the typical week, so it misses surges.
- The likely range held 77% of actual weeks, against a target of 80%.

## How I kept the tests fair
- Every model is tested on dates **after** its training data, never on a random split.
- Models are chosen on separate validation dates. The no-show and complaint test sets were used only for final scores.
- Repeated complaint letters are removed, so the same text cannot be in both training and test data.
- A patient's history counts only visits that were over before the new booking was made.
- An automated test checks that the sales features cannot see future weeks.

## Limits
- The data is old: Brazil 2016, United States 2015-2016 and a UK shop 2009-2011. Retrain before any real use.
- The no-show data covers only six weeks of appointments, so patient history is short.
- The sales model has seen only one Christmas.

## Project layout
```
streamlit_app.py     app entry point
app_pages/           one file per page
ml/                  data cleaning, features, training and evaluation
models/              trained models
reports/             test results, read by the app
data/processed/      weekly sales used by the forecast page
tests/               automated tests, run on every push
```

## Retrain
Put the raw files in place as described in [data/raw/README.md](data/raw/README.md), then:
```bash
pip install -r requirements-dev.txt
python -m ml.no_show
python -m ml.complaints
python -m ml.sales
python -m pytest
```

## Data and licences
The code is under the MIT licence. The data belongs to its owners:
- **Medical Appointment No Shows**, Joni Hoppen, Kaggle. Listed for non-commercial use, so do not sell the no-show
  model. Check the Kaggle page for current terms.
- **Consumer Complaint Database**, US Consumer Financial Protection Bureau.
- **Online Retail II**, Daqing Chen, UCI Machine Learning Repository, CC BY 4.0. `data/processed/` holds weekly totals
  made from it.

Built by [Zeeshan Tariq](https://www.linkedin.com/in/zeeshantariqpkn).
