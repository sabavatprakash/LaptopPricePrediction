import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

# Load dataset
df = pd.read_csv("laptop_data.csv")

# Remove unwanted column
df.drop(columns=['Unnamed: 0'], inplace=True)

# Clean RAM and Weight
df['Ram'] = df['Ram'].str.replace('GB', '').astype(int)
df['Weight'] = df['Weight'].str.replace('kg', '').astype(float)

# Columns to encode
categorical_columns = [
    'Company',
    'TypeName',
    'ScreenResolution',
    'Cpu',
    'Memory',
    'Gpu',
    'OpSys'
]

encoders = {}

for col in categorical_columns:
    encoder = LabelEncoder()
    df[col] = encoder.fit_transform(df[col])
    encoders[col] = encoder

# Features and target
X = df.drop('Price', axis=1)
y = df['Price']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = DecisionTreeRegressor(random_state=42)
model.fit(X_train, y_train)

# Save
joblib.dump(model, "model.pkl")
joblib.dump(encoders, "encoder.pkl")

print("Model saved successfully!")