import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

# Task 1: KNN Subscription Classifier
df = pd.read_csv("bank.csv", sep=";")
print("Dataset rows:", len(df))

numeric = ["age", "balance"]
categorical = ["job", "housing"]
X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print("Train/test rows:", len(X_train), "/", len(X_test))

preprocessing = ColumnTransformer([
    ("numbers", StandardScaler(), numeric),
    ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)
])
model = Pipeline([
    ("prepare", preprocessing),
    ("classifier", KNeighborsClassifier(n_neighbors=3))
])
model.fit(X_train, y_train)
predicted = model.predict(X_test)
probability = model.predict_proba(X_test)[:, 1]

print("Confusion matrix (rows=actual [no, yes], columns=predicted [no, yes]):")
print(confusion_matrix(y_test, predicted, labels=[0, 1]))
print("Precision:", f"{precision_score(y_test, predicted, zero_division=0):.3f}")
print("Recall:", f"{recall_score(y_test, predicted, zero_division=0):.3f}")
print("F1-score:", f"{f1_score(y_test, predicted, zero_division=0):.3f}")
print("ROC-AUC:", f"{roc_auc_score(y_test, probability):.3f}")
print("False positive (FP): The model predicts subscription = yes, but the customer actually did not subscribe.")
print("False negative (FN): The model predicts subscription = no, but the customer actually subscribed.")
