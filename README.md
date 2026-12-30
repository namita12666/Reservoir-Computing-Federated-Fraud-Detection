# Anomaly-Based Fraud Detection using Reservoir Computing and Federated Learning

Research project conducted at **Nagoya Institute of Technology (NITech), Japan**, under the **Sakura Science Exchange Programme**.

**Author:** Namita Wayal  
**Research Supervisor:** Prof. Gouhei Tanaka  
**Home Institution:** Indian Institute of Information Technology (IIIT), Dharwad  
**Research Period:** October–November 2026

## Abstract

Financial fraud detection involves identifying complex temporal anomalies while addressing data-sharing restrictions across financial institutions.

This project investigates an Incremental Federated Mahalanobis Distance-based Reservoir Computing (Inc-Fed MDRS) framework for anomaly detection in transaction time series.

The framework combines a fixed Echo State Network with incremental federated statistical aggregation, allowing distributed clients to collaboratively model normal transaction behaviour without transferring raw transaction records.

## Research Objectives

- Capture temporal transaction patterns using Reservoir Computing.
- Detect fraudulent behaviour using Mahalanobis distance.
- Investigate statistical equivalence between centralised and federated models.
- Reduce communication overhead in distributed learning.
- Evaluate calibration-based adaptive reservoir parameter selection.

## Methodology

```mermaid
flowchart TD
    A[Synthetic Transaction Generation] --> B[Causal Feature Engineering]
    B --> C[Reservoir Computing]
    C --> D[Local Gaussian Statistics]
    D --> E[Incremental Federated Aggregation]
    E --> F[Mahalanobis Anomaly Scoring]
    F --> G[Performance Evaluation]
```

The implementation uses a custom vectorised leaky Echo State Network and Chan's parallel statistical update formula to aggregate client-level sufficient statistics.

## Experimental Setup

| Parameter | Configuration |
|---|---|
| Transactions | 348,004 |
| Customers | 2,000 |
| Terminals | 10,000 |
| Simulation period | 90 days |
| Fraud rate | 1.18% |
| Federated clients | 5 |
| Reservoir units | 100 |
| Training period | 49 days |
| Calibration period | 14 days |
| Testing period | 27 days |

### Fraud Scenarios

- **S1 — High Amount:** Unusually large transactions.
- **S2 — Compromised Terminal:** Fraud associated with compromised payment terminals.
- **S3 — Leaked Card:** Abnormally increased transaction amounts following card compromise.

![Dataset Analysis](results/fig1_dataset.png)

## Key Research Findings

- Federated statistical aggregation reproduces the centralised Gaussian model to floating-point precision.
- The reported maximum relative anomaly-score difference is approximately 4.4 × 10⁻¹⁴.
- Federated statistics require approximately 0.72 MB of upload data, compared with 72.46 MB for raw reservoir states.
- Reservoir-based anomaly detection demonstrates useful performance for behavioural fraud patterns, particularly leaked-card scenarios.
- Adaptive reservoir parameter selection is investigated across ten independent random seeds.

## Experimental Results

![Model Evaluation](results/fig2_results.png)

The framework is evaluated against:

- Centralised MDRS
- Incremental Federated MDRS
- Local-only MDRS
- Personalised Federated MDRS
- Raw-feature Mahalanobis Distance
- Isolation Forest

Evaluation metrics include ROC-AUC, Average Precision, Precision, Recall, F1-score and Card Precision@k.

## Reservoir State Visualisation

Principal Component Analysis (PCA) is used to visualise the high-dimensional reservoir states.

![Reservoir State PCA](results/fig3_pca.png)

## Ablation and Improvement Study

The research investigates the effects of:

- Feature engineering
- Reservoir size
- Leak-rate optimisation
- Temporal score smoothing
- Personalised federated modelling

![Improvement Study](results/fig4_improvement_study.png)

## Adaptive Reservoir Computing

A calibration-based grid search selects reservoir hyperparameters:

- Spectral radius
- Input scaling
- Leak rate

The adaptive configuration is compared against the default configuration across ten random seeds. Parameter selection uses calibration metrics rather than test-set performance.

![Adaptive Reservoir Evaluation](results/fig5_adaptive_reservoir.png)

## Repository Structure

```text
├── docs/          # Research documentation and presentation
├── notebooks/     # Original experimental notebook
├── results/       # Experimental metrics and figures
├── src/           # Modular Python implementation
├── requirements.txt
└── README.md
```

## Technologies Used

- Python
- NumPy
- Pandas
- SciPy
- Scikit-learn
- Matplotlib
- Jupyter Notebook
- ReservoirPy (reference validation)

## Installation

```bash
git clone https://github.com/namita12666/Reservoir-Computing-Federated-Fraud-Detection.git
cd Reservoir-Computing-Federated-Fraud-Detection
pip install -r requirements.txt
```

The original experimental workflow is available in the `notebooks/` directory.

## Limitations and Future Work

- Evaluation is currently based on synthetic transaction data.
- Context-dependent fraud remains difficult to detect without additional metadata.
- Secure aggregation and formal privacy guarantees remain future work.
- Further evaluation on real-world financial datasets is required.

## Research Presentation

[View the Sakura Science research presentation](docs/research_presentation.pdf)

## Reproducibility Note

The presentation and archived experiment outputs represent different experimental configurations or execution stages. Their numerical results should not be treated as a single verified run. Full-scale reproduction and reconciliation of the archived results remain pending.

## Acknowledgements

I gratefully acknowledge Prof. Gouhei Tanaka for his research supervision and guidance, Nagoya Institute of Technology for hosting the research programme, and the Sakura Science Exchange Programme for providing this international research opportunity.
