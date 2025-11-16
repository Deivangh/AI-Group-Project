import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re
import nltk
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Download tokenizer (only first time)
nltk.download('punkt')

# Step 1: Load dataset
df = pd.read_csv("Medicaldataset.csv")

# Step 2: Encode target variable ('Result') if it's in text form
df['Result'] = df['Result'].map({'negative': 0, 'positive': 1})
df.columns = df.columns.str.strip()

# Step 3: Select relevant columns
selected_columns = [
    "Age",
    "Gender",
    "Heart rate",
    "Systolic blood pressure",
    "Diastolic blood pressure",
    "Blood sugar",
    "CK-MB",
    "Troponin",
    "Result"
]
df_selected = df[selected_columns].copy()

# Step 4: Handle missing values
df_selected.fillna(df_selected.mean(numeric_only=True), inplace=True)

# Step 5: Encode categorical columns
if df_selected['Gender'].dtype == 'object':
    df_selected['Gender'] = LabelEncoder().fit_transform(df_selected['Gender'])

# Step 6: Split data
X = df_selected.drop(columns=["Result"])
y = df_selected["Result"]

# Step 7: Train-test split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Step 8: Standardize
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Step 9: Train model
model = RandomForestClassifier(
    n_estimators=250,
    random_state=42,
    max_features='sqrt',
    max_depth=30,
    min_samples_split=5,
    min_samples_leaf=1
)
model.fit(X_train_scaled, y_train)

# Step 10: Evaluate model
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Negative", "Positive"]))

# Step 11: Confusion matrix
conf_matrix = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,5))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap="Blues",
            xticklabels=["Negative", "Positive"],
            yticklabels=["Negative", "Positive"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title(f"Confusion Matrix (Accuracy: {accuracy * 100:.2f}%)")
plt.show()

# ---------------------- 🧩 NLP INPUT SECTION ------------------------

def extract_features_from_text(text):
    text = text.lower()

    # Initialize defaults (in case user misses something)
    data = {
        "Age": 0,
        "Gender": 1,  # 1=Male, 0=Female
        "Heart rate": 0,
        "Systolic blood pressure": 0,
        "Diastolic blood pressure": 0,
        "Blood sugar": 0,
        "CK-MB": 0,
        "Troponin": 0
    }

    # Extract numbers and keywords using regex
    age = re.search(r'(\d+)\s*(?:years|year|yrs|yr)?', text)
    if age:
        data["Age"] = int(age.group(1))

    if "female" in text or "woman" in text or "girl" in text:
        data["Gender"] = 0
    elif "male" in text or "man" in text or "boy" in text:
        data["Gender"] = 1

    hr = re.search(r'heart rate\s*(\d+)', text)
    if hr:
        data["Heart rate"] = int(hr.group(1))

    sys_bp = re.search(r'systolic\s*(\d+)', text)
    if sys_bp:
        data["Systolic blood pressure"] = int(sys_bp.group(1))

    dia_bp = re.search(r'diastolic\s*(\d+)', text)
    if dia_bp:
        data["Diastolic blood pressure"] = int(dia_bp.group(1))

    sugar = re.search(r'blood sugar\s*(\d+)', text)
    if sugar:
        data["Blood sugar"] = int(sugar.group(1))

    ckmb = re.search(r'ck[- ]?mb\s*([\d\.]+)', text)
    if ckmb:
        data["CK-MB"] = float(ckmb.group(1))

    troponin = re.search(r'troponin\s*([\d\.]+)', text)
    if troponin:
        data["Troponin"] = float(troponin.group(1))

    return pd.DataFrame([data])


# Example: User enters natural text
print("\n🧠 Enter patient details in natural language:")
user_input = input("➡️ ")

features = extract_features_from_text(user_input)
features_scaled = scaler.transform(features)

prediction = model.predict(features_scaled)[0]
result = "Positive (Heart Issue Detected)" if prediction == 1 else "Negative (Normal)"

print("\n🔍 Extracted Data:")
print(features)
print("\n🩺 Prediction Result:", result)

