# VANET Intrusion Detection System (IDS)

This repository contains a machine learning-based Intrusion Detection System (IDS) for Vehicular Ad-hoc Networks (VANETs). It features a multi-modal sequence data preprocessing pipeline, Bidirectional LSTM (BiLSTM) and LightGBM classifiers, and an ensemble decision fusion mechanism using Dempster-Shafer Theory (DST).

---

## 📌 Project Overview
Vehicles in a VANET communicate via safety messages (e.g. position, speed, and message type). This project is designed to detect several types of security attacks that inject anomalies into this data:
*   **Constant / GPS Spoofing**: Injecting coordinates with static or constant offset jumps.
*   **Offset Attack**: Adding fixed offsets to real telemetry data.
*   **Random Attack**: Injecting random coordinate noises.
*   **Wormhole Attack**: Abrupt relocation of vehicle position telemetry to distant coordinates.
*   **Replay Attack**: Repeating historical telemetry messages from memory.
*   **Eventual Stop**: Ceasing to update movements (telemetry denial/drop).

---

## 📂 Directory Structure

```text
├── data/
│   └── vanet_dataset.csv             # Labeled message dataset compiled from simulations
├── splits/                           # Train/Val/Test split partitions (CSV)
├── vectors/                          # Sequence tensors and scalers (.npz & .pkl)
├── models/                           # Trained models, metrics, and visual plots
│   ├── bilstm/                       # Bidirectional LSTM model weights, metrics, and plots
│   │   ├── bilstm_model.pt           # Trained multiclass BiLSTM model
│   │   ├── bilstm_binary.pt          # Trained binary BiLSTM model
│   │   └── accuracy_loss_plot.png    # BiLSTM training progress plot
│   ├── lightgbm/                     # LightGBM booster text, metrics, and tree plots
│   │   ├── lightgbm_model.txt        # Trained LightGBM booster model
│   │   └── lightgbm_tree_399.png     # Rendered tree structure plot
│   ├── random_forest/                # Serialized Random Forest classifiers
│   │   └── random_forest.pkl         # Pickled Scikit-Learn Random Forest model
│   └── evaluation_results.txt        # Comparative evaluation summaries across models
├── src/
│   ├── preprocess_fixed.py           # Parses raw Veins simulator JSON logs into unified dataset
│   ├── generate_data.py              # Generates synthetic telemetry logs (Alternative source)
│   ├── split_dataset.py              # Stratifies dataset splits by attack type
│   ├── vectorize_sequences.py        # Normalizes data and creates sliding sequence windows
│   ├── subsample_vectors.py          # Subsamples sequence tensors for fast training
│   ├── train_bilstm_multiclass.py    # Trains and evaluates the multiclass BiLSTM model
│   ├── train_lstm.py                 # Trains and evaluates a binary BiLSTM model
│   ├── train_lightbgm.py             # Trains and evaluates the multiclass LightGBM classifier
│   ├── tune_hyper_param.py           # Performs grid search for optimal BiLSTM hyperparameters
│   ├── dst_fusion.py                 # Fuses BiLSTM & LightGBM predictions using Dempster-Shafer Theory
│   └── plot_lightgbm_tree.py         # Utility that plots individual trees in the LightGBM booster
├── project_plan.md                   # Daily roadmap, objectives, and roadmap logs
└── README.md                         # Project documentation (this file)
```

---

## 🚀 Execution Pipeline (Step-by-Step)

To run the entire pipeline from raw simulation files to ensembled evaluations, run the following commands sequentially:

### 1. Compile Dataset (Preprocessing)
If you have raw Veins simulator JSON logs stored inside `results/run1_results/` and `results/run2_results/`:
```bash
python src/preprocess_fixed.py
```
*Alternatively*, if you want to generate a synthetic dataset from a simple local python simulation:
```bash
python src/generate_data.py
```
This generates the unified file `data/vanet_dataset.csv`.

### 2. Split the Dataset
Split the dataset into training, validation, and test partitions, stratified by the attack target label:
```bash
python src/split_dataset.py --csv data/vanet_dataset.csv --out_dir splits --train_frac 0.70 --val_frac 0.15
```

### 3. Generate Sequence Tensors (Vectorization)
Normalize continuous kinematic features and create temporal sliding sequence windows (default length 20):
```bash
python src/vectorize_sequences.py --split_dir splits --out_dir vectors --seq_len 20
```

### 4. Down-sample Sequence Vectors (Recommended for prototyping)
Create smaller versions (10% of samples) to speed up training of deep learning models:
```bash
python src/subsample_vectors.py --vec_dir vectors --frac 0.1
```

### 5. Train & Evaluate Models

#### A. Bidirectional LSTM (BiLSTM)
To train the neural network, open [src/train_bilstm_multiclass.py](file:///Users/matteo/Desktop/Administrative%20paperwork/SJTU_internship/Network%20Security/vanet_ids_project/src/train_bilstm_multiclass.py) and modify the main block to call `train()` instead of `run_test_evaluation()`, then run:
```bash
python src/train_bilstm_multiclass.py
```
To run validation and test evaluations after training (uncomment `run_test_evaluation()` in main):
```bash
python src/train_bilstm_multiclass.py
```

#### B. LightGBM Booster
To flatten the sequence tensors and train the gradient boosted decision trees:
```bash
python src/train_lightbgm.py
```

#### C. Hyperparameter Optimization (Optional)
To perform a grid search optimization for the BiLSTM architecture:
```bash
python src/tune_hyper_param.py
```

#### D. Plot LightGBM Decision Trees (Optional)
To generate and save a visual plot of the final decision tree in the LightGBM booster model:
```bash
python src/plot_lightgbm_tree.py
```

### 6. Perform Ensemble Fusion
To fuse predictions from the trained BiLSTM (`models/bilstm/bilstm_model.pt`) and LightGBM (`models/lightgbm/lightgbm_model.txt`) using Dempster-Shafer combination rules:
```bash
python src/dst_fusion.py
```

---

## 📊 Performance Results & Analysis

The classifiers were trained on the subsampled datasets (`train_small.npz`, `val_small.npz`) and evaluated on the test set (`test_small.npz`). The label indices mapped in `vectors/meta.pkl` are:
*   `0`: **`constant`** (Constant-value GPS spoofing attack)
*   `1`: **`normal`** (Legitimate telemetry messages)
*   `2`: **`offset`** (Offset-value GPS spoofing attack)
*   `3`: **`random`** (Random-value GPS spoofing attack)

### 📈 Overall Performance Comparison
| Classifier | Test Accuracy | Macro Avg F1 | Weighted Avg F1 | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **LightGBM** | 82.48% | 0.24 | 0.75 | Tabular tree model; collapses to majority class predictor |
| **BiLSTM** | 82.47% | 0.34 | 0.77 | Sequential model; captures some temporal attack shifts |
| **Fused (DST Ensemble)** | **82.80%** | **-** | **-** | Combined belief state improves correctness on test set |

---

### 📝 Detailed Classification Breakdowns

#### 📘 BiLSTM Multiclass Classifier
```text
Accuracy: 82.47%

              precision    recall  f1-score   support

           0       0.47      0.10      0.16      6904
           1       0.84      0.98      0.90     42024
           2       0.42      0.11      0.17      1790
           3       0.36      0.08      0.13       192

    accuracy                           0.82     50910
   macro avg       0.52      0.32      0.34     50910
weighted avg       0.77      0.82      0.77     50910
```

#### 🌲 LightGBM Tabular Classifier
```text
Accuracy: 82.48%

              precision    recall  f1-score   support

         0.0       0.75      0.00      0.00      6904
         1.0       0.83      1.00      0.90     42024
         2.0       0.41      0.00      0.01      1790
         3.0       0.10      0.04      0.06       192

    accuracy                           0.82     50910
   macro avg       0.52      0.26      0.24     50910
weighted avg       0.80      0.82      0.75     50910
```

---

### 🔍 Deep Dive Analysis

#### 1. Severe Class Imbalance
The test dataset contains **50,910** samples, of which **42,024** (82.5%) represent legitimate (`normal`) traffic. Because of this massive imbalance, a baseline majority-classifier that predicts `normal` for all inputs would achieve exactly **82.5%** accuracy. Both models are heavily biased towards this majority class, explaining their high accuracies but low F1-scores on the minority attack classes.

#### 2. Sequence vs. Tabular Model Characteristics
*   **BiLSTM (Sequential Model)**: By processing sequences of length 20, the BiLSTM captures temporal trajectory shifts. This enables it to detect coordinates changing in ways that conflict with speed and message type context, yielding a **~10% recall** on `constant` and `offset` spoofing attacks.
*   **LightGBM (Tabular Model)**: Because the temporal dimensions are flattened, LightGBM struggles to extract sequential state transitions. Consequently, it collapses into a majority class classifier, predicting `normal` (1.0) for almost all inputs and securing **0% recall** on `constant` and `offset` attacks.

#### 3. Dempster-Shafer Theory (DST) Fusion Benefits
Ensembling the predictions using DST fusion pushes the overall accuracy to **82.80%** (a 0.32% absolute improvement). Because the models possess complementary prediction confidence boundaries, the Dempster-Shafer evidence fusion rules successfully discount conflicting belief states and resolve marginal classification boundaries.

#### 4. Mitigations for Future Iterations
To improve minority attack classification:
*   Apply class-weight adjustments in the CrossEntropy loss for the BiLSTM.
*   Incorporate SMOTE or sequential minority oversampling during vectorization.
*   Explore temporal-specific tree algorithms (like XGBoost with windowed feature aggregates) rather than basic sequence flattening.

---

## 🧠 Key Technical Details & Nuances

### Multi-modal Sequences
The BiLSTM network consumes sequence data in two modalities:
1.  **Continuous Kinematics (3D)**: Normalized values of `posX`, `posY`, and `speed`.
2.  **Categorical Message Types**: Sequence of message type IDs which is passed through an Embedding layer (`nn.Embedding`) before being concatenated with numerical features.

### Tabular Sequence Flattening
Since LightGBM only ingests 2D tabular arrays, `src/train_lightbgm.py` flattens the sequence dimension. A sequence of shape `[N, seq_len, 3]` and categorical sequence `[N, seq_len]` are reshaped and concatenated horizontally to produce a single tabular feature vector of shape `[N, seq_len * 4]` per sample.

### Dempster-Shafer Theory (DST) Fusion
Instead of simply averaging outputs, [src/dst_fusion.py](file:///Users/matteo/Desktop/Administrative%20paperwork/SJTU_internship/Network%20Security/vanet_ids_project/src/dst_fusion.py) interprets softmax scores as evidence masses ($m_1$ and $m_2$). It combines them by calculating class agreement and normalizing by the degree of classification conflict ($1 - \text{conflict}$). If the models are in complete contradiction ($\text{conflict} = 1.0$), it falls back to simple probability averaging.

