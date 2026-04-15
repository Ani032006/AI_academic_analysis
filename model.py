import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix

import matplotlib.pyplot as plt
from sklearn import tree
import seaborn as sns

# ==============================
# 1. LOAD DATA
# ==============================
data = pd.read_csv("student_data.csv")

# ==============================
# 2. ENCODE CATEGORICAL DATA
# ==============================
label_encoders = {}

for col in data.columns:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    label_encoders[col] = le

# ==============================
# 3. SPLIT DATA
# ==============================
X = data.drop("Final Result", axis=1)
y = data["Final Result"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ==============================
# 4. DECISION TREE MODEL
# ==============================
dt_model = DecisionTreeClassifier()
dt_model.fit(X_train, y_train)

dt_pred = dt_model.predict(X_test)

# ==============================
# 5. LOGISTIC REGRESSION MODEL
# ==============================
lr_model = LogisticRegression(max_iter=200)
lr_model.fit(X_train, y_train)

lr_pred = lr_model.predict(X_test)

# ==============================
# 6. ACCURACY COMPARISON
# ==============================
print("\n--- MODEL ACCURACY ---")
print("Decision Tree Accuracy:", accuracy_score(y_test, dt_pred))
print("Logistic Regression Accuracy:", accuracy_score(y_test, lr_pred))

# ==============================
# 7. CONFUSION MATRIX
# ==============================
cm = confusion_matrix(y_test, dt_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix (Decision Tree)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ==============================
# 8. DECISION TREE VISUALIZATION
# ==============================
plt.figure(figsize=(12,8))
tree.plot_tree(dt_model, filled=True, feature_names=X.columns)
plt.title("Decision Tree Visualization")
plt.show()

# ==============================
# 9. USER INPUT PREDICTION
# ==============================
print("\n--- USER INPUT PREDICTION ---")

try:
    study = float(input("Enter study hours: "))
    attendance = float(input("Enter attendance (%): "))
    sleep = float(input("Enter sleep hours: "))

    # Convert input to proper format
    internet = input("Internet usage (Low/Medium/High): ").strip().capitalize()
    participation = input("Participation (Low/Medium/High): ").strip().capitalize()
    grades = input("Previous grades (Good/Average/Poor): ").strip().capitalize()

    # Encode categorical inputs
    internet_enc = label_encoders["Internet Usage"].transform([internet])[0]
    participation_enc = label_encoders["Participation"].transform([participation])[0]
    grades_enc = label_encoders["Previous Grades"].transform([grades])[0]

    user_data = np.array([[study, attendance, sleep,
                           internet_enc, participation_enc, grades_enc]])

    prediction = dt_model.predict(user_data)
    result = label_encoders["Final Result"].inverse_transform(prediction)

    print("\nPredicted Result:", result[0])

except Exception as e:
    print("Invalid input! Please use correct format.")
    print("Error:", e)