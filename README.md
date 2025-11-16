# Week 8: Data Poisoning Experiment

This project investigates the impact of data poisoning on a machine learning model's performance.

It uses the classic Iris dataset to run a series of automated experiments. A script, `train_poisoned.py`, iteratively trains a Logistic Regression model on data with increasing levels of "poisoning" (0%, 5%, 10%, and 50%).

The primary goal is to log the validation results of each run to **MLflow** to clearly demonstrate and quantify the "Garbage In, Garbage Out" principle. We do this by training on corrupted data but always validating against a clean, held-out test set.

## 🗂️ File Utility

This project contains two key files:

### 1. `train_poisoned.py`

* **Utility:** This is the main executable script that runs the entire experiment.
* **Function:**
    1.  **Loads Data:** Loads the clean Iris dataset from `sklearn.datasets`.
    2.  **Splits Data:** Splits the data into a `train` set and a `test` set. The `test` set is kept clean and is *never* poisoned.
    3.  **Poisons Data:** A function `poison_data()` takes the `train` set and a `poison_level` (e.g., `0.05` for 5%). It then:
        * Selects that percentage of random rows.
        * Replaces their feature data (sepal length, etc.) with random numerical noise.
        * Replaces their labels with random classes (0, 1, or 2).
    4.  **Trains Model:** A new Logistic Regression model is trained on this poisoned training dataset.
    5.  **Evaluates Model:** The model's performance is measured by testing it against the **clean test set**.
    6.  **Logs to MLflow:** The script connects to the MLflow server (using the `MLFLOW_TRACKING_URI` environment variable), logs the `poison_level` as a parameter, and logs the final `test_accuracy` as a metric.

### 2. `requirements.txt`

* **Utility:** A standard file listing all necessary Python dependencies.
* **Function:**
    * Ensures a reproducible environment for any user or CI/CD runner.
    * Key libraries include: `mlflow` (for experiment tracking) and `scikit-learn` (for the model, metrics, and dataset).

---

## 🚀 How to Run the Experiment

1.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

2.  **Set MLflow Server Address:**
    You must tell the script where to log its results.
    ```bash
    export MLFLOW_TRACKING_URI='http://localhost:5000'
    ```

3.  **Run the Experiments:**
    Execute the script four times, once for each poison level.

    ```bash
    # Run 1: 0% poison (The baseline control)
    python train_poisoned.py --poison_level 0.0

    # Run 2: 5% poison
    python train_poisoned.py --poison_level 0.05

    # Run 3: 10% poison
    python train_poisoned.py --poison_level 0.10

    # Run 4: 50% poison
    python train_poisoned.py --poison_level 0.50
    ```

---

## 📊 How to See the Results

1.  Open your MLflow UI in a browser (`http://EXTERNAL_IP:5000`).
2.  Navigate to the **"Iris Data Poisoning"** experiment.
3.  Select all four new runs.
4.  Click the **"Compare"** button.

You will see a clear visualization (like the Parallel Coordinates plot) showing the `test_accuracy` metric dropping dramatically as the `poison_level` parameter increases, proving the negative impact of corrupted training data.