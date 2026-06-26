import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
IMAGES_DIR = os.path.join(ROOT, "images")
MODELS_DIR = os.path.join(ROOT, "models")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(IMAGES_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df["species"] = iris.target_names[iris.target]

df.to_csv(os.path.join(DATA_DIR, "Iris.csv"), index=False)

X = df.drop(columns=["species"])
y = df["species"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=300, random_state=42),
)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

joblib.dump(model, os.path.join(MODELS_DIR, "iris_model.pkl"))

plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="species", order=df["species"].value_counts().index)
plt.title("Species Distribution")
plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, "species_distribution.png"))
plt.close()

plt.figure(figsize=(10, 8))
sns.pairplot(df, hue="species", diag_kind="kde")
plt.savefig(os.path.join(IMAGES_DIR, "pairplot.png"), dpi=200)
plt.close()

corr = df.drop(columns=["species"]).corr()
plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, "correlation_heatmap.png"))
plt.close()

cm = confusion_matrix(y_test, predictions, labels=np.unique(y))
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=np.unique(y), yticklabels=np.unique(y))
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, "confusion_matrix.png"))
plt.close()

print(f"Model accuracy: {accuracy:.2%}")
print(classification_report(y_test, predictions))
