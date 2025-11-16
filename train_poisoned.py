import os
import argparse
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

def poison_data(X_train, y_train, poison_level):
    """
    Poisons a percentage of the training data.
    
    Replaces feature values with random noise and labels with random classes.
    """
    if poison_level == 0.0:
        return X_train, y_train
        
    print(f"Poisoning {poison_level*100}% of the training data...")
    
    # Ensure reproducibility
    np.random.seed(42)
    
    # Calculate number of rows to poison
    n_poison = int(len(X_train) * poison_level)
    if n_poison == 0:
        return X_train, y_train
        
    # Get random indices to poison
    poison_indices = np.random.choice(X_train.index, n_poison, replace=False)
    
    # Create copies to avoid modifying the original data
    X_poisoned = X_train.copy()
    y_poisoned = y_train.copy()
    
    # Find data bounds for realistic noise
    min_val = X_train.min().min()
    max_val = X_train.max().max()
    
    # Replace feature data with random noise
    noise_features = np.random.uniform(
        min_val, max_val, size=(n_poison, X_train.shape[1])
    )
    X_poisoned.loc[poison_indices] = noise_features
    
    # Replace labels with random labels (0, 1, or 2)
    noise_labels = np.random.randint(0, 3, size=n_poison)
    y_poisoned.loc[poison_indices] = noise_labels
    
    print(f"Poisoned {len(poison_indices)} rows.")
    return X_poisoned, y_poisoned

def main(args):
    """
    Runs a single data poisoning experiment and logs it to MLflow.
    """
    
    # 1. Load and split the *clean* data first
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = pd.Series(iris.target)
    
    # Split into train and a clean test set
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 2. Poison the training data
    X_poisoned, y_poisoned = poison_data(
        X_train, y_train, args.poison_level
    )

    # 3. Connect to MLflow
    # Make sure your MLFLOW_TRACKING_URI is set as an environment variable
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    mlflow.set_experiment("Iris Data Poisoning")
    
    with mlflow.start_run() as run:
        print(f"Starting MLflow run: {run.info.run_name}")
        
        # 4. Log parameters
        mlflow.log_param("poison_level", args.poison_level)
        mlflow.log_param("model_type", "LogisticRegression")
        
        # 5. Train model on (potentially) poisoned data
        model = LogisticRegression(max_iter=200)
        model.fit(X_poisoned, y_poisoned)
        
        # 6. Evaluate model on the *CLEAN* test set
        y_pred = model.predict(X_test)
        test_accuracy = accuracy_score(y_test, y_pred)
        
        print(f"Poison Level: {args.poison_level*100}% | Clean Test Accuracy: {test_accuracy:.4f}")
        
        # 7. Log metrics
        mlflow.log_metric("test_accuracy", test_accuracy)
        
        # 8. Log the model
        mlflow.sklearn.log_model(model, "model")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run data poisoning experiments.")
    parser.add_argument(
        "--poison_level",
        type=float,
        required=True,
        help="Fraction of training data to poison (e.g., 0.0, 0.05, 0.1, 0.5)"
    )
    args = parser.parse_args()
    main(args)