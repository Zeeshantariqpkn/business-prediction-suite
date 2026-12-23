# Raw data

The raw files are not in this repository. The app does not need them; they are only needed to retrain.
Save each file here under the name shown.

| Save as | Dataset | Copy used for this project |
|---|---|---|
| `no_show.csv` | [Medical Appointment No Shows](https://www.kaggle.com/datasets/joniarroba/noshowappointments) (Kaggle) | `data/dataset.csv` in [kb22/Medical-Appointment-No-Show-Prediction](https://github.com/kb22/Medical-Appointment-No-Show-Prediction) |
| `complaints.csv` | [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/) | `consumer_complaints.csv.zip` (unzip it) in [shubhamchouksey/Consumer-Complaint-Classification](https://github.com/shubhamchouksey/Consumer-Complaint-Classification) |
| `onlineretail2.rda` | [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) (UCI) | `data/onlineretail2.rda` in [allanvc/onlineretail2](https://github.com/allanvc/onlineretail2) |

A fresh download from the CFPB has newer complaints and different column names, so `ml/complaints.py` would need
small changes to read it.
