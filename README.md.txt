Project Overview
This project addresses the "Validation Bottleneck" in invasive species management. While citizen science platforms like iNaturalist provide high-frequency spatial data, the data is often "noisy" (containing misidentifications or low-quality imagery).

We developed a Mediator Agent—a Convolutional Neural Network (CNN) based on the MobileNetV2 architecture—to act as an automated decision gate. The pipeline extracts "Outsider Data" (unverified observations) via the iNaturalist API and filters them using a strict 80% confidence threshold.

Key Results
Workload Reduction: 82% of raw observations were identified as environmental noise and discarded.

Precision: 1.00 (Zero false positives in the final validated dataset).

Invasion Fronts: Successfully identified dense reproductive colonies in Southern Quebec, distinguishing them from random spatial noise.

Repository Structure
quebec_master_pipeline.py: The core automation script. It handles API extraction, model training (Transfer Learning), and GIS export.

performance_analysis.py: Generates the Accuracy Dashboard (Confusion Matrix, Confidence Distribution, etc.).

outputs/: Contains the final GeoPackage (.gpkg) files for use in QGIS.

requirements.txt: List of necessary Python libraries.

Installation & Reproducibility
To reproduce the figures and results found in the thesis, follow these steps:

1. Environment Setup
It is recommended to use an Anaconda environment:

Bash
conda create -n phragmites_env python=3.12
conda activate phragmites_env
pip install tensorflow geopandas matplotlib seaborn requests pandas pyogrio Pillow
2. Running the Pipeline
Execute the master script to fetch data and generate the spatial outputs:

Bash
python quebec_master_pipeline.py
3. Generating Performance Metrics
Run the analysis script to view the Accuracy Dashboard:

Bash
python performance_analysis.py
Technical Limitations & Errors
Model Availability: Due to GitHub's 100MB file size limit, the pre-trained .h5 model file is not included. Running quebec_master_pipeline.py will re-train the agent locally.

API Rate Limiting: The iNaturalist API may return HTTP 429 errors if queried too rapidly. The script includes time.sleep delays to mitigate this.

Seasonal Latency: As of April 2026, Quebec is in a post-winter thaw. To ensure data availability for this thesis, the search window was shifted to the 2023-2025 growing seasons.

False Negatives: The agent prioritizes Precision over Recall. Legitimate observations with poor lighting or blur may be rejected to ensure zero false alarms for management teams.

Data Sources
Training Data: iNaturalist "Research Grade" observations (Taxon 52715 & 52821).

Validation Baseline: Données Québec Sentinelle (Ministère de l'Environnement du Québec).