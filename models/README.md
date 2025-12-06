# Fuzzy ARTMAP for Network Traffic Anomaly Detection

## 1. Project Overview

This project is a complete, from-scratch MATLAB implementation of a **Fuzzy ARTMAP** neural network. The model is designed to perform supervised learning and is applied here to the task of **network traffic anomaly detection** using a subset of the CIC-IDS 2017 dataset.

The system is built to be an "incremental learner," meaning it can learn from new data samples one by one without having to be retrained on the entire dataset.

---

## 2. Key Features

* **Fuzzy ARTMAP Model:** A full implementation of the Fuzzy ARTMAP architecture, including all necessary components for training (`ARTMAP_Learn`), classification (`ARTMAP_Classify`), and data preprocessing (`ART_Complement_Code`).
* **Robust Preprocessing:** Implements a specialized **Log Transform + MinMax Scaling** pipeline. This handles the highly skewed nature of network traffic data, which is critical for both model accuracy and stability.
* **Training & Prediction Pipeline:** Includes two main scripts:
    1.  `main_experiment.m` for training, evaluating, and saving a new model.
    2.  `predict_new_data.m` for loading a saved model and classifying new, unseen data.
* **Efficient Logging:** The training script uses **epoch-level metadata logging** to track model convergence (total categories, weight changes) without causing the "Out of Memory" errors that result from per-sample logging.

---

## 3. How It Works: The ARTMAP Pipeline

This model uses a specific, multi-step process for both training and prediction.

1.  **Load Data:** The `main_experiment.m` script starts by loading the `subset_50000.csv` file and splitting it into training (80%) and testing (20%) sets.
2.  **Preprocess Data:** This is the most critical step.
    * **Log Transform:** To handle extreme outliers in features like `Flow Duration`, a `log(x+1)` transform is applied to all "skewed" columns. This compresses the outliers without discarding them.
    * **MinMax Scaling:** After the log transform, a standard MinMax scaler (`(x - min) / (max - min)`) is used to get all 19 features into the `[0, 1]` range. The `min` and `max` values are calculated *only* from the training set.
3.  **Format for ARTMAP:** The model's internal functions require two more steps:
    * **Transpose:** The data is transposed from `[Samples x Features]` to `[Features x Samples]`.
    * **Complement Coding:** `ART_Complement_Code.m` is called to expand the 19 features into 38. This is the "Fuzzy" part of Fuzzy ART, which uses a feature `x` and its complement `1-x` to represent data.
4.  **Train Model:** The `ARTMAP_Learn.m` script feeds the 38-feature, preprocessed data to the network, one sample at a time.
    * The **ARTa** module clusters the input data.
    * The **ARTb** module holds the "ground truth" labels.
    * The **Map Field** links them. If ARTa makes a wrong prediction, the Map Field triggers "match tracking," forcing ARTa to find a new or better category.
5.  **Evaluate & Save:** After training, the script evaluates the model's performance on the test set using a **Confusion Matrix**, **Precision/Recall/F1-Scores**, and plots of the model's convergence. The final, trained `trainedNet` is saved to `my_artmap_model.mat`.
6.  **Predict:** The `predict_new_data.m` script loads the `my_artmap_model.mat`. It then applies the *exact same* preprocessing pipeline (using the *saved* `min` and `max` values from training) to the new, unseen data before classifying it.

---

## 4. Files in This Repository

### Core Model Functions (`.m`)

* `ARTMAP_Learn.m`: The main training function. Contains the logic for match tracking and epoch-level logging.
* `ARTMAP_Classify.m`: Classifies new data using a trained network.
* `ARTMAP_Create_Network.m`: Initializes a new, empty network struct.
* `ARTMAP_Add_New_Category.m`: Used by the learner to add a new category (neuron) when a new pattern is found.
* `ART_Activate_Categories.m`: Calculates the "choice function" to find the best-matching category.
* `ART_Calculate_Match.m`: Calculates the "match function" to perform the vigilance test.
* `ART_Complement_Code.m`: Performs the complement coding preprocessing (`[x, 1-x]`).
* `ART_Update_Weights.m`: Updates a category's weights when it learns a new sample.

### Main Scripts (`.m`)

* `main_experiment.m`: **(Run this first)** Loads, preprocesses, trains, and evaluates the model. Saves the final `trainedNet` and preprocessing parameters to `my_artmap_model.mat`.
* `predict_new_data.m`: **(Run this second)** Loads `my_artmap_model.mat` and uses it to classify new, unlabeled data from `subset_5000_testing.csv`.

### Data Files (`.csv`)

* `subset_50000.csv`: The labeled dataset for training and testing.
* `subset_5000_testing.csv`: An example unlabeled dataset for prediction.

### Model Output

* `my_artmap_model.mat`: The final, saved model file. Contains the `trainedNet` struct, `X_min`, `range`, and `skewed_cols` variables needed for prediction.
* `predictions_output.csv`: The output of the prediction script, containing the final classifications.

---

## 5. How to Use This Project

### Part 1: Training Your Model

1.  Place all `.m` files and your `subset_50000.csv` dataset in the same MATLAB folder.
2.  Open `main_experiment.m`.
3.  You can adjust parameters at the top of the script, such as the list of `skewed_cols` or the `net.vigilance` parameter (a value closer to 1.0 will create more categories).
4.  Run the script.
5.  **Outputs:**
    * A file named `my_artmap_model.mat` will be saved.
    * Figures showing the Confusion Matrix and Model Convergence will be displayed.
    * Precision/Recall/F1 scores will be printed to the console.

### Part 2: Predicting New Data

1.  Make sure `my_artmap_model.mat` (from Part 1) is in your folder.
2.  Place your new, unlabeled data (e.g., `subset_5000_testing.csv`) in the folder.
3.  Open `predict_new_data.m`.
4.  Run the script.
5.  **Outputs:**
    * A new file named `predictions_output.csv` will be created, containing the model's predictions (one for each row of the input file).