import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler, PowerTransformer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import r2_score, mean_squared_error, accuracy_score
import warnings
warnings.filterwarnings("ignore")

# ===================== LOAD DATA =====================
df = pd.read_csv("yield.csv")
print("Dataset Loaded Successfully ✅")
print(df.head())

target = "Value"
X = df.drop(columns=[target])
y = df[target]

# ===================== ENCODE CATEGORICAL COLUMNS =====================
cat_cols = X.select_dtypes(include=['object']).columns
encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    encoders[col] = le
    print(f"Encoded {col}")

# ===================== HANDLE NUMERIC COLUMNS =====================
num_cols = X.select_dtypes(include=np.number).columns
X[num_cols] = X[num_cols].fillna(X[num_cols].median())

# ===================== TRANSFORM + SCALE =====================
pt = PowerTransformer(method='yeo-johnson')
X[num_cols] = pt.fit_transform(X[num_cols])

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ===================== SPLIT DATA =====================
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# ===================== REGRESSION MODELS =====================
regressors = {
    "LinearRegression": LinearRegression(),
    "Ridge": Ridge(),
    "Lasso": Lasso(),
    "RandomForestRegressor": RandomForestRegressor(),
    "GradientBoostingRegressor": GradientBoostingRegressor()
}

best_reg_model = None
best_r2 = -np.inf
for name, model in regressors.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    r2 = r2_score(y_test, preds)
    mse = mean_squared_error(y_test, preds)
    print(f"{name}: R2 = {r2:.4f}, MSE = {mse:.4f}")
    if r2 > best_r2:
        best_r2 = r2
        best_reg_model = model_name = name
        best_model = model

print(f"\n✅ Best Regression Model: {model_name} (R² = {best_r2:.4f})")

# ===================== CLASSIFICATION MODELS =====================
median_value = np.median(y)
y_class = (y > median_value).astype(int)

X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_scaled, y_class, test_size=0.2, random_state=42)

classifiers = {
    "LogisticRegression": LogisticRegression(max_iter=1000),
    "RandomForestClassifier": RandomForestClassifier(),
    "GradientBoostingClassifier": GradientBoostingClassifier(),
    "KNeighborsClassifier": KNeighborsClassifier(),
    "DecisionTreeClassifier": DecisionTreeClassifier(),
    "SVC": SVC(probability=True),
    "GaussianNB": GaussianNB(),
    "AdaBoostClassifier": AdaBoostClassifier()
}

best_acc = -np.inf
for name, model in classifiers.items():
    model.fit(X_train_c, y_train_c)
    preds = model.predict(X_test_c)
    acc = accuracy_score(y_test_c, preds)
    print(f"{name}: Accuracy = {acc:.4f}")
    if acc > best_acc:
        best_acc = acc
        best_clf_model = name
        best_class_model = model

print(f"\n✅ Best Classification Model: {best_clf_model} (Accuracy = {best_acc:.4f})")

# ===================== SAVE MODELS =====================
joblib.dump(best_model, "best_regressor.pkl")
joblib.dump(best_class_model, "best_classifier.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(encoders, "encoders.pkl")
joblib.dump(pt, "power_transformer.pkl")

print("\n🎉 Models Saved Successfully!")
print("Files: best_regressor.pkl, best_classifier.pkl, scaler.pkl, encoders.pkl, power_transformer.pkl")
