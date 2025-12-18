# app.py
# -----------------
import streamlit as st
import pandas as pd
import joblib
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import r2_score, mean_squared_error

# Load dataset
X, y = fetch_california_housing(return_X_y=True, as_frame=True)
df = X.copy()
df['MedHouseVal'] = y
X = df.drop('MedHouseVal', axis=1)
y = df['MedHouseVal']

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Preprocessing pipeline
numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])
preprocessor = ColumnTransformer(transformers=[('num', numeric_transformer, numeric_features)])

# Model pipeline
model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', KNeighborsRegressor())
])

# Hyperparameter tuning
param_grid = {
    'regressor__n_neighbors': [3, 5, 7, 9],
    'regressor__weights': ['uniform', 'distance'],
    'regressor__p': [1, 2]
}
grid_search = GridSearchCV(model_pipeline, param_grid, cv=5, n_jobs=-1, scoring='r2')
grid_search.fit(X_train, y_train)
best_model = grid_search.best_estimator_

# Evaluate on test set
y_pred = best_model.predict(X_test)
st.sidebar.write(f"Test R2 Score: {r2_score(y_test, y_pred):.4f}")
st.sidebar.write(f"Test MSE: {mean_squared_error(y_test, y_pred):.4f}")

# Save the model (optional, to reuse later)
joblib.dump(best_model, 'california_housing_knn_model.pkl')

# Streamlit app
st.title("🏠 California Housing Price Prediction")
st.write("Predict median house value in California.")

def user_input_features():
    MedInc = st.sidebar.slider('Median Income', 0.0, 15.0, 3.8)
    HouseAge = st.sidebar.slider('House Age', 1, 100, 30)
    AveRooms = st.sidebar.slider('Average Rooms', 1.0, 15.0, 5.0)
    AveBedrms = st.sidebar.slider('Average Bedrooms', 0.5, 5.0, 1.0)
    Population = st.sidebar.slider('Population', 1, 50000, 1000)
    AveOccup = st.sidebar.slider('Average Occupancy', 1.0, 10.0, 3.0)
    Latitude = st.sidebar.slider('Latitude', 32.0, 42.0, 34.0)
    Longitude = st.sidebar.slider('Longitude', -125.0, -114.0, -118.0)
    data = {
        'MedInc': MedInc,
        'HouseAge': HouseAge,
        'AveRooms': AveRooms,
        'AveBedrms': AveBedrms,
        'Population': Population,
        'AveOccup': AveOccup,
        'Latitude': Latitude,
        'Longitude': Longitude
    }
    return pd.DataFrame(data, index=[0])

input_df = user_input_features()
st.subheader("User Input Features")
st.write(input_df)

# Predict using the trained model
prediction = best_model.predict(input_df)
st.subheader("Predicted Median House Value")
st.write(f"${prediction[0]*100000:.2f}")
