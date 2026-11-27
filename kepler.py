# 1. Import Libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

# 2. Load the Dataset
# Note: The filename here has the double .csv.csv to match your exact file
df = pd.read_csv("koi_cumulative.csv.csv", comment="#")

# 3. Data Analysis & Preprocessing
print("Target Distribution:")
print(df['koi_disposition'].value_counts())

# For this simple binary classifier, let's focus on two classes.
df_binary = df[df['koi_disposition'].isin(['CONFIRMED', 'FALSE POSITIVE'])].copy()

# Convert the text target into numbers (1 for CONFIRMED, 0 for FALSE POSITIVE)
df_binary['target'] = df_binary['koi_disposition'].apply(lambda x: 1 if x == 'CONFIRMED' else 0)

# Select a few physically meaningful numerical features for our first model.
features = [
    'koi_period',    # Orbital period
    'koi_depth',     # Transit depth
    'koi_prad',      # Planet radius
    'koi_teq',       # Equilibrium temperature
    'koi_steff',     # Stellar effective temperature
    'koi_slogg'      # Stellar surface gravity
]
X = df_binary[features]
y = df_binary['target']

# Split the data (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 4. Build the ML Pipeline
pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy="median")),
    ('scaler', StandardScaler()),
    ('classifier', SGDClassifier(random_state=42, class_weight='balanced'))
])

# 5. Train and Evaluate the Model
y_train_pred = cross_val_predict(pipeline, X_train, y_train, cv=3)

print("\n--- Training Set Evaluation (Cross-Validation) ---")
print("Confusion Matrix:\n", confusion_matrix(y_train, y_train_pred))
print(f"Precision: {precision_score(y_train, y_train_pred):.3f}")
print(f"Recall:    {recall_score(y_train, y_train_pred):.3f}")
print(f"F1 Score:  {f1_score(y_train, y_train_pred):.3f}")

# Finally, fit on the full training set and evaluate on the unseen test set.
pipeline.fit(X_train, y_train)
y_test_pred = pipeline.predict(X_test)

print("\n--- Final Test Set Evaluation ---")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_test_pred))
print(f"Precision: {precision_score(y_test, y_test_pred):.3f}")
print(f"Recall:    {recall_score(y_test, y_test_pred):.3f}")
print(f"F1 Score:  {f1_score(y_test, y_test_pred):.3f}")