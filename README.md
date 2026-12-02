# Performance-Aware Aggregation in Cross-Silo Federated Learning for Multi-Country Road Accident Data

Final-year thesis, B.Sc. in CSE, Premier University, Chattogram (2026).
Supervisor: Estiak Ahamed Sazid.
Authors: Rohit Kumar Chowdhury, Maimuna Begum Fahima, Srabon Dhar.

> This repository holds our final-year thesis on federated learning for road accident data from Bangladesh, the USA and India. We studied how a shared model can learn from three countries whose accident labels mean different things, and whether a smarter way of weighting each country's contribution (our FC-APA method) helps.

> It was a team effort with Rohit Kumar Chowdhury and Maimuna Begum Fahima, under the guidance of our supervisor, Estiak Ahamed Sazid. My focus was the experimental side: finding and checking the datasets, planning how the study would go from raw data to final results, and setting up, running and testing all 820 experiments. I also helped review the report and corrected mistakes in it.
## In one paragraph
Road accident data from Bangladesh, the USA and India differs in size, features and, most importantly, in what the "severity" label means. Instead of forcing the labels into one scale, this project trains **one shared neural-network trunk** with a **separate output head per country**, and studies how the server should **weight each country's update** when aggregating. The work proposes **FC-APA** (Fairness-Constrained Adaptive Performance-Aware Aggregation) and compares it with 8 other strategies.
 
## Datasets and credits
All data comes from public sources. Full credit goes to the original authors and providers. The datasets are not included in this repository; please download them from the links below and follow each provider's license and citation requests.
 
| Country | Dataset | Credit | Link |
|---|---|---|---|
| Bangladesh | Motorbike accident severity analysis dataset (v3, Mendeley Data, 2025) | M. M. H. Matin | https://doi.org/10.17632/rm8t8kmhpj.3 |
| USA | US Accidents (2016 to 2023) | Sobhan Moosavi | https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents |
| India | India road accident dataset, predictive analysis | K. Yadav | https://www.kaggle.com/datasets/khushikyad001/india-roadaccident-dataset-predictive-analysis |
 
The thesis also notes that the origin and reuse license of the India dataset still need independent checking.
 
## Setup
| Client | Native labels | Train / Val / Test |
|---|---|---|
| Bangladesh (motorbike accidents) | No Accident / Moderate / Severe | 10,570 / 2,265 / 2,265 |
| USA (US-Accidents) | Traffic-impact levels 1 to 4 | 60,000 / 30,000 / 30,000 |
| India | Minor / Serious / Fatal | 2,100 / 450 / 450 |
 
- Shared trunk: 5 categorical embeddings + 8 numeric/missing flags, then 128 and 64 ReLU layers (12,076 parameters). Only the trunk is aggregated.
- 20 communication rounds, 3 local epochs, AdamW, 10 seeds (42 to 51), fixed split seed 2024.
- It is a **single-process simulation**, not a deployed or privacy-certified system.
## FC-APA in short
Each client gets a score from its sample size, validation macro-F1, calibrated confidence (adjusted for expected calibration error) and feature coverage. Scores are clipped at 3x the median, normalised, then mixed with uniform weights (lambda = 0.2) so no client's weight falls below about 0.067.
 
## Results (mean macro-F1 over 10 seeds)
| Scenario | FedAvg | Equal-weight | FC-APA |
|---|---|---|---|
| A: natural sizes | 0.408 | 0.429 | 0.431 |
| B: balanced sizes | 0.402 | 0.396 | 0.409 |
| C: extreme imbalance | 0.302 | 0.390 | **0.399** |
| D: class skew | 0.407 | 0.426 | 0.431 |
 
Honest takeaways:
- FC-APA helps most when one client dominates by size (C: +0.097 over FedAvg).
- In scenario A, **local-only training (0.441) was still the best**, and FedNova (0.435) was competitive.
- Simple equal weighting is a strong baseline.
- Gains in the average did **not** consistently improve the worst-performing client.
- Results hold for one fixed split and are not evidence of a universal accident-severity model.
## Repository contents
- `02_experiments.ipynb`: federated experiments (shared trunk and country heads, 9 methods, 4 scenarios) and the analysis of saved results. Written for Google Colab.
- `docs/`: thesis PDF and defense slides.
- `requirements.txt`
## How to run
1. Download the three datasets from the links in "Datasets and credits".
2. Open `02_experiments.ipynb` in Google Colab. It expects these files in `/content/data` and saves results to `/content/drive/MyDrive/thesis/stage2` (change `DATA_DIR` and `OUT_DIR` in the settings cell if running elsewhere):
   - `MotorBike_Accident_Severity_Analysis.csv` (Bangladesh)
   - `US_Accidents_March23.csv` (USA)
   - `accident_prediction_india.csv` (India)
3. For a quick test, set `QUICK = True` in the settings cell (2 seeds, scenario A only, 3 rounds). The full study (10 seeds, 4 scenarios, 820 runs) takes many hours on Colab.
## Checked against the notebook
The saved outputs of the full run (820 of 820 experiments finished) match the thesis for the paired differences (FC-APA minus FedAvg: +0.0229, +0.0074, +0.0973, +0.0240 in scenarios A to D) and for the scenario A scores.
 
## Errata for the submitted thesis
Two small errors in Section 6.1 and two other slips are corrected here:
- Local-only (0.441) beats FedAvg (0.408) by about **0.033**, not 0.023.
- FedAvg and equal weighting differ by about **0.021**. The 0.002 gap is between FC-APA and equal weighting.
- In the Introduction, the sentence about FedAvg weights should end: "about 82.6% of the aggregation weight (Bangladesh 14.5%, India 2.9%)".
- The citation "[ref21]" in Section 2.3.4 should be [19].
## Quick review: what to know about this work
**What problem does it solve?** Combining accident data from several countries without pooling raw records, when the labels are not equivalent.
 
**What is federated learning?** Each client trains locally and sends only model parameters. A server averages them into a shared model.
 
**What does cross-silo mean?** A small number of organizations (here three: Bangladesh, USA and India), each holding its own dataset, take part in every training round. This differs from cross-device learning, where millions of phones or sensors join. Here it is simulated on one machine.
 
**What does non-IID mean?** The clients' data is not drawn from the same distribution. In this study the clients differ in size (60,000 vs 2,100 training rows), in available fields, and in what the severity label means.
 
**Why separate heads?** Bangladesh "No Accident", India "Minor" and a US traffic-delay level are different things. Mapping them to one scale would claim they are the same.
 
**Why is this multi-task prediction?** Each country is its own prediction task with its own labels (3, 4 and 3 classes). The tasks share one trunk that learns common patterns from weather, time, lighting and road fields, while each head stays local.
 
**Why not plain FedAvg?** It weights clients by data size, so the 60,000-sample US client gets about 83% of the say.
 
**What is adaptive aggregation?** The server decides each client's weight from client information (validation macro-F1, confidence, calibration, feature coverage and size) instead of data size alone. FC-APA is one such rule.
 
**What does client fairness mean here?** No single client should dominate the shared model. FC-APA guarantees every client a minimum weight of about 0.067. This is a limit on influence only: it did not consistently improve the weakest client's accuracy.
 
**What is macro-F1?** The average F1 across classes, so rare classes count as much as common ones.
 
**Biggest limitations?** One fixed split, simulated (not networked), unverified label meaning (especially Bangladesh "No Accident" and the India dataset source), no formal privacy guarantees.
 
**What is next?** Audit label definitions and licenses, test on group-aware splits, run factorial ablations, add secure aggregation or differential privacy.
 
## License
Code: MIT License (see `LICENSE`). The thesis report and slides in `docs/` are shared for reading. Please cite the thesis if you use the ideas. The datasets belong to their original providers.
 
