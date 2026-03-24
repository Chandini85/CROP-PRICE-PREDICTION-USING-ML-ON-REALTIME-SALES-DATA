import pandas as pd
import numpy as np
import time
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, roc_curve, auc, precision_recall_curve)

# Classifiers
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier, VotingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

# ---------------------------
# Pandas Display Options
# ---------------------------
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)

# ---------------------------
# Load dataset from CSV
# ---------------------------
data = pd.read_csv(r"C:\Users\korad\OneDrive\Desktop\Minor Project 1(5th sem)\present\FINAL_crop_dataset-VERSION.csv")

# Encode categorical features
le_state = LabelEncoder()
le_crop = LabelEncoder()
le_target = LabelEncoder()

data['State'] = le_state.fit_transform(data['State'])
data['Crop'] = le_crop.fit_transform(data['Crop'])
data['Target'] = le_target.fit_transform(data['crop_wise_modal_price_class'])

X = data[['State','Crop','Min_Price','Max_Price','Modal_Price']]
y = data['Target']

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Standardize features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ---------------------------
# Define models
# ---------------------------
models = {
    "Logistic Regression": LogisticRegression(multi_class='ovr', max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),
    "Gradient Boosting": GradientBoostingClassifier(),
    "KNN": KNeighborsClassifier(),
    "SVM": SVC(probability=True),
}

# Stacking Classifier
estimators = [
    ('lr', LogisticRegression(max_iter=1000)),
    ('rf', RandomForestClassifier()),
    ('gb', GradientBoostingClassifier())
]
models["Stacking"] = StackingClassifier(estimators=estimators, final_estimator=LogisticRegression())

# Voting Classifier
models["Voting"] = VotingClassifier(estimators=[
    ('lr', LogisticRegression(max_iter=1000)),
    ('dt', DecisionTreeClassifier()),
    ('rf', RandomForestClassifier())
], voting='soft')

# ---------------------------
# Evaluation function
# ---------------------------
def evaluate_model(name, model, X_train, X_test, y_train, y_test):
    results = {}
    start_total = time.time()
    
    # Training
    start_train = time.time()
    model.fit(X_train, y_train)
    end_train = time.time()
    
    # Testing
    start_test = time.time()
    y_pred = model.predict(X_test)
    end_test = time.time()
    
    # Metrics
    results['Accuracy'] = accuracy_score(y_test, y_pred)
    results['Precision'] = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    results['Recall'] = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    results['F1 Score'] = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    results['Confusion Matrix'] = confusion_matrix(y_test, y_pred)
    
    # Timing
    results['Training Time'] = end_train - start_train
    results['Testing Time'] = end_test - start_test
    results['Execution Time'] = time.time() - start_total
    
    # Print metrics
    print(f"\n=== {name} ===")
    for k,v in results.items():
        if k != 'Confusion Matrix':
            print(f"{k}: {v}")
    print("Confusion Matrix:\n", results['Confusion Matrix'])
    
    # Confusion Matrix Heatmap
    plt.figure(figsize=(4,3))
    sns.heatmap(results['Confusion Matrix'], annot=True, fmt='d', cmap='Blues')
    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()
    
    # ROC & PR Curves (One-vs-Rest)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)
        y_test_bin = label_binarize(y_test, classes=np.unique(y))
        
        # ROC Curve
        plt.figure()
        for i in range(y_test_bin.shape[1]):
            if y_test_bin[:, i].sum() == 0:
                continue
            fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_prob[:, i])
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f"Class {i} (AUC = {roc_auc:.2f})")
        plt.plot([0, 1], [0, 1], 'k--')
        plt.title(f"ROC Curve - {name}")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.legend()
        plt.show()
        
        # Precision-Recall Curve
        plt.figure()
        for i in range(y_test_bin.shape[1]):
            if y_test_bin[:, i].sum() == 0:
                continue
            prec, rec, _ = precision_recall_curve(y_test_bin[:, i], y_prob[:, i])
            plt.plot(rec, prec, label=f"Class {i}")
        plt.title(f"Precision-Recall Curve - {name}")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.legend()
        plt.show()

    return results

# ---------------------------
# Run all models
# ---------------------------
all_results = {}
for name, model in models.items():
    all_results[name] = evaluate_model(name, model, X_train, X_test, y_train, y_test)

# ---------------------------
# Build Summary Table
# ---------------------------
summary_data = []
for name, metrics in all_results.items():
    summary_data.append({
        "Model": name,
        "Accuracy": metrics["Accuracy"],
        "Precision": metrics["Precision"],
        "Recall": metrics["Recall"],
        "F1 Score": metrics["F1 Score"],
        "Training Time": metrics["Training Time"],
        "Testing Time": metrics["Testing Time"],
        "Execution Time": metrics["Execution Time"]
    })

summary_df = pd.DataFrame(summary_data)
print("\n=== Summary Table of All Models ===")
print(summary_df)

# Optional: Save to CSV/Excel
summary_df.to_csv("model_performance_summary.csv", index=False)
# summary_df.to_excel("model_performance_summary.xlsx", index=False)

# Visualize metrics (Accuracy) for comparison
plt.figure(figsize=(10, 5))
sns.barplot(x="Model", y="Accuracy", data=summary_df)
plt.title("Model Accuracy Comparison")
plt.xticks(rotation=45)
plt.show()
