# Clinical Early Warning System (EWS)

## Project Overview
The Clinical Early Warning System (EWS) is a comprehensive deep learning pipeline designed to predict patient deterioration and triage medical notes. The project transitions from foundational Deep Neural Networks (DNNs) on tabular vitals data to advanced Sequential Models (LSTMs, GRUs) for temporal analysis, and finally integrates a state-of-the-art Transformer architecture for Natural Language Processing (NLP) of clinical notes.

## Datasets
This pipeline is built on 100% authentic, real-world clinical datasets to simulate a genuine healthcare environment:
1. **Patient Survival Prediction (Kaggle)**: Contains over 90,000 patient encounters with 85 vitals and demographic features. Used for Generations 1 & 2 to predict `hospital_death`.
2. **Medical Abstracts Text Classification Corpus**: A dataset of 11,550 medical abstracts categorized into 5 classes. Automatically downloaded by the notebook and used for Generation 3 to classify text into "Cardiovascular" vs "Other".

## Model Architecture & Generations
The project is structured into three progressive generations of deep learning models:

### Generation 1: DNN Baseline
A feed-forward Deep Neural Network (DNN) used as a baseline to evaluate standard tabular classification.
- Compares SGD vs. Adam optimizers.
- Performs ablation studies on regularization techniques (Dropout and Batch Normalization).

### Generation 2: Sequential Models
Leverages recurrent architectures to capture temporal dependencies in 12-hour sliding windows of patient vitals.
- Models implemented: **LSTM**, **GRU**, and **BiLSTM**.
- Demonstrates how context over time drastically improves the recall of positive cases compared to the baseline DNN.

### Generation 3: Hugging Face `Bio_ClinicalBERT`
Replaces simple custom architectures with the industry-standard `emilyalsentzer/Bio_ClinicalBERT` (110M parameters) from the Hugging Face Transformers library.
- **Strategy 1 (Frozen Base)**: Only the classification head is trained.
- **Strategy 2 (Full Fine-tuning)**: All parameters are fine-tuned using `AdamW` and linear learning rate scheduling.
- **Attention Visualization**: Hooks natively into Hugging Face outputs to generate a heatmap of CLS token attention weights.

## Key Results
The results clearly demonstrate the progression of model capabilities:
- **Baseline DNN**: Achieved ~93.3% Accuracy but severely struggled with class imbalance, outputting a poor Recall of ~25.8%.
- **Frozen ClinicalBERT**: Achieved ~81% Accuracy and a Cardiovascular abstract Recall of 33%.
- **Full Fine-tuned ClinicalBERT**: By fine-tuning all 110M parameters, the Cardiovascular abstract **Recall skyrocketed to 73%** while pushing overall Accuracy to ~85%. 

These robust metrics validate the necessity of leveraging specialized pre-trained models (like `Bio_ClinicalBERT`) for complex medical NLP tasks rather than relying on frozen representations or simple baselines.

## How to Run
1. Ensure `dataset.csv` is present in the working directory or mounted via Kaggle.
2. The notebook requires a GPU-enabled environment (e.g., Kaggle, Google Colab, or a local machine with CUDA) for feasible training times on Generation 3.
3. Open `clinical-warning-system.ipynb` (or `DL_Assignment.ipynb`).
4. Select **Restart Kernel and Run All Cells**.
5. The notebook will automatically install required dependencies (`transformers`), download the text dataset, train the models, and generate comparison graphs (e.g., confusion matrices, recall bar charts, and attention heatmaps).

## Files Included
- `clinical-warning-system.ipynb`: The executed, final Jupyter Notebook containing all code, outputs, and metrics.
- `DL_Assignment.ipynb`: The clean, unexecuted Jupyter Notebook template.
- `dataset.csv`: The tabular Patient Survival Prediction dataset.
- `report.md`: A detailed report on model choices, clinical implications, and ethical considerations.
