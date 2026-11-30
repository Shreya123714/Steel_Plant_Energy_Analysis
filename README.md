# AI-Driven Industrial Energy Monitoring and Optimisation
Steel manufacturing is energy-intensive. Electricity is required to operate production equipment, motors, drives, pumps, compressors and auxiliary systems.

However, not all electricity consumption necessarily contributes directly to productive operations.

# This project explores the following question:
How can industrial electricity consumption data be used to identify potential energy inefficiencies, anticipate demand and explore opportunities for reducing energy costs and emissions?
The broader objective is to demonstrate how data analytics and machine learning can support industrial energy monitoring and help identify opportunities for more efficient electricity utilisation.

## Key Insights from the dataset
- 91.6% is Running energy share which is 878,688 kWh
- 8.4% is Idle energy share which is 80,948 kWh
The idle classification is based on a consumption threshold, rather than verified equipment operating status.

## Project Workflow
The project is organised into the following analytical stages:
-Data preparation: Loading, cleaning and preparing electricity consumption data.

-Energy distribution analysis: Examining consumption patterns and low-consumption periods.

-Tariff analysis: Exploring potential load shifting between tariff periods.

-CO₂ scenarios: Estimating potential emissions reductions under assumed energy-saving scenarios.

-Anomaly detection: Identifying unusual consumption readings using statistical and machine-learning techniques.

-Energy forecasting: Comparing a Gradient Boosting model against baseline forecasting methods.

Monitoring replay: Evaluating forecast deviations using a simulated monitoring process.

## Limitation 
1.The low-consumption classification is a proxy and does not establish whether equipment is actually idle.

2.Tariff-shifting and CO₂ reduction outputs are scenario estimates based on assumptions.

3.Detected anomalies indicate unusual patterns and require further investigation; they are not confirmed equipment faults.

4.Forecasting performance is evaluated against baseline methods and does not guarantee future accuracy.


## Technology Used
Python, Pandas and Numpy, Matplotlib, Scikit-learn, Streamlit, Google Colab

# Dataset Sources
V E, S., Shin, C., & Cho, Y. (2021). Steel Industry Energy Consumption [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52G8C.
