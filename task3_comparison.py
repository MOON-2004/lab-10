import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

# Task 3: Compare six candidates using validation F1, then evaluate the winner once on test data
df = pd.read_csv("bank.csv", sep=";")
numeric = ["age", "balance", "campaign", "previous"]
categorical = ["job", "education", "housing", "loan"]
X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

# First reserve 20% for final testing; then split the remaining 80% into 60% train / 20% validation.
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
X_train, X_valid, y_train, y_valid = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
)
print("Train/validation/test rows:", len(X_train), "/", len(X_valid), "/", len(X_test))

def make_preprocessing():
    return ColumnTransformer([
        ("numbers", StandardScaler(), numeric),
        ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)
    ])

candidates = []
for k in [3, 5, 9]:
    candidates.append((f"KNN (n_neighbors={k})", KNeighborsClassifier(n_neighbors=k)))
for depth in [3, 5, 8]:
    candidates.append((f"Decision Tree (max_depth={depth})", DecisionTreeClassifier(max_depth=depth, random_state=42)))

scores = []
for name, classifier in candidates:
    model = Pipeline([
        ("prepare", make_preprocessing()),
        ("classifier", classifier)
    ])
    model.fit(X_train, y_train)
    valid_pred = model.predict(X_valid)
    score = f1_score(y_valid, valid_pred, zero_division=0)
    scores.append((score, name, classifier))
    print(f"Validation F1 - {name}: {score:.3f}")

best_score, best_name, best_classifier = max(scores, key=lambda item: item[0])
print(f"\nChosen classifier: {best_name}")
print(f"Best validation F1-score: {best_score:.3f}")

# After selection, refit the chosen configuration on train + validation data.
# The test set has not been used for model selection.
X_train_valid = pd.concat([X_train, X_valid])
y_train_valid = pd.concat([y_train, y_valid])
final_model = Pipeline([
    ("prepare", make_preprocessing()),
    ("classifier", best_classifier)
])
final_model.fit(X_train_valid, y_train_valid)
test_pred = final_model.predict(X_test)
test_prob = final_model.predict_proba(X_test)[:, 1]
print("\nFinal test confusion matrix (rows=actual [no, yes], columns=predicted [no, yes]):")
print(confusion_matrix(y_test, test_pred, labels=[0, 1]))
print(f"Precision: {precision_score(y_test, test_pred, zero_division=0):.3f}")
print(f"Recall: {recall_score(y_test, test_pred, zero_division=0):.3f}")
print(f"F1-score: {f1_score(y_test, test_pred, zero_division=0):.3f}")
print(f"ROC-AUC: {roc_auc_score(y_test, test_prob):.3f}")
print("False negatives are customers who subscribed but were predicted as non-subscribers.")
print("Recall measures the proportion of actual subscribers the model correctly identifies.")
print("Low recall means many potential subscribers are missed, so false negatives may be costly for the bank.")
