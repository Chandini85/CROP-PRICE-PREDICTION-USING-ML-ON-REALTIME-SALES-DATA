import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
import pickle

# --------------------------------------------------
# 1. Load dataset
# --------------------------------------------------
df = pd.read_csv(r"C:\Users\korad\OneDrive\Desktop\Minor Project 1(5th sem)\present\FINAL_crop_dataset-VERSION.csv")

# Required Columns:
# State | Crop | Day | Month | Year | Modal_Price_Class (High/Medium/Low)

# If Date is available instead of Day/Month/Year:
# df["Date"] = pd.to_datetime(df["Date"])
# df["Day"] = df["Date"].dt.day
# df["Month"] = df["Date"].dt.month
# df["Year"] = df["Date"].dt.year

# --------------------------------------------------
# 2. Encode categorical data
# --------------------------------------------------
le_state = LabelEncoder()
le_crop = LabelEncoder()

df["State_enc"] = le_state.fit_transform(df["State"])
df["Crop_enc"] = le_crop.fit_transform(df["Crop"])

# --------------------------------------------------
# 3. Select input/output features
# --------------------------------------------------
X = df[["State_enc", "Crop_enc", "Day", "Month", "Year"]]
y = df["crop_wise_modal_price_class"] 

# --------------------------------------------------
# 4. Split dataset
# --------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --------------------------------------------------
# 5. Train Decision Tree Classifier
# --------------------------------------------------
model = DecisionTreeClassifier(
    max_depth=5,
    min_samples_leaf=10,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train, y_train)

# --------------------------------------------------
# 6. Check Accuracy
# --------------------------------------------------
accuracy = model.score(X_test, y_test)
print(f"Model Accuracy: {accuracy:.2f}")

# --------------------------------------------------
# 7. Save model + encoders
# --------------------------------------------------
with open("crop_model.pkl", "wb") as f:
    pickle.dump((model, le_state, le_crop), f)

print("Model saved as crop_model.pkl")

