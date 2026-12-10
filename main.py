
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==============================
# TRAIN MODEL
# ==============================

def train_model():

    print("\nLoading Dataset...")

    df = pd.read_csv("House_Rent_Dataset.csv")

    # Floor preprocessing
    df['Floor_Number'] = df['Floor'].str.split(' out of ').str[0]
    df['Total_Floors'] = df['Floor'].str.split(' out of ').str[1]

    df['Floor_Number'] = df['Floor_Number'].replace('Ground', '0')

    df['Floor_Number'] = pd.to_numeric(
        df['Floor_Number'], errors='coerce'
    )

    df['Total_Floors'] = pd.to_numeric(
        df['Total_Floors'], errors='coerce'
    )

    df.loc[
        df['Floor'].str.startswith('Upper Basement'),
        'Floor_Number'
    ] = -1

    df.loc[
        df['Floor'].str.startswith('Lower Basement'),
        'Floor_Number'
    ] = -2

    df['Total_Floors'] = df['Total_Floors'].fillna(
        df['Total_Floors'].median()
    )

    df['Floor_Number'] = df['Floor_Number'].fillna(
        df['Floor_Number'].median()
    )

    # Date preprocessing
    df['Posted On'] = pd.to_datetime(
        df['Posted On'], format='%Y-%m-%d'
    )

    df['Posted_Month'] = df['Posted On'].dt.month
    df['Posted_Year'] = df['Posted On'].dt.year

    df.drop(
        columns=['Floor', 'Posted On', 'Area Locality'],
        inplace=True
    )

    # Categorical encoding
    categorical_features = [
        'Area Type',
        'City',
        'Furnishing Status',
        'Tenant Preferred',
        'Point of Contact'
    ]

    df = pd.get_dummies(
        df,
        columns=categorical_features,
        drop_first=True,
        dtype=int
    )

    # Features and target
    X = df.drop('Rent', axis=1)
    y = df['Rent']

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Scaling
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Log transformation
    y_train_log = np.log1p(y_train)

    # Model training
    model = LinearRegression()
    model.fit(X_train_scaled, y_train_log)

    # Prediction
    y_pred = np.expm1(model.predict(X_test_scaled))

    # Evaluation
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print("\nModel Training Completed!")
    print("\nModel Performance")
    print("---------------------------")
    print(f"MAE:  {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R2 Score: {r2:.4f}")

    # Save model
    joblib.dump(
        {
            'model': model,
            'scaler': scaler,
            'columns': X.columns.tolist()
        },
        'house_rent_model.pkl'
    )

    print("\nModel saved successfully!")


# ==============================
# PREDICT HOUSE RENT
# ==============================

def predict_rent():

    try:
        saved_data = joblib.load('house_rent_model.pkl')

    except FileNotFoundError:
        print("\nModel not found! Please train the model first.")
        return

    print("\nEnter House Details")
    print("---------------------------")

    area_type = input("Area Type: ").strip().title()
    city = input("City: ").strip().title()
    furnishing = input("Furnishing: ").strip().title()
    tenant = input("Tenant Preferred: ").strip().title()
    contact = input("Point of Contact: ").strip().title()

    area_type = input(
        "Area Type (Super Area/Carpet Area/Built Area): "
    )

    city = input(
        "City (Mumbai/Chennai/Bangalore/Hyderabad/Delhi/Kolkata): "
    )

    furnishing = input(
        "Furnishing (Furnished/Semi-Furnished/Unfurnished): "
    )

    tenant = input(
        "Tenant Preferred (Bachelors/Bachelors/Family/Family): "
    )

    contact = input(
        "Point of Contact (Contact Owner/Contact Agent/Contact Builder): "
    )

    month = int(input("Posted Month (1-12): "))
    year = int(input("Posted Year (e.g. 2022): "))

    # Create input DataFrame
    input_data = pd.DataFrame([{
        'BHK': bhk,
        'Size': size,
        'Bathroom': bathroom,
        'Floor_Number': floor_number,
        'Total_Floors': total_floors,
        'Posted_Month': month,
        'Posted_Year': year,
        'Area Type': area_type,
        'City': city,
        'Furnishing Status': furnishing,
        'Tenant Preferred': tenant,
        'Point of Contact': contact
    }])

    # Categorical encoding
    categorical_features = [
        'Area Type',
        'City',
        'Furnishing Status',
        'Tenant Preferred',
        'Point of Contact'
    ]

    input_data = pd.get_dummies(
        input_data,
        columns=categorical_features,
        drop_first=True,
        dtype=int
    )

    # Match training columns
    input_data = input_data.reindex(
        columns=saved_data['columns'],
        fill_value=0
    )

    # Scaling
    scaled_data = saved_data['scaler'].transform(input_data)

    # Predict rent
    predicted_log = saved_data['model'].predict(scaled_data)

    predicted_rent = np.expm1(predicted_log[0])

    print("\n==============================")
    print("      RENT PREDICTION")
    print("==============================")
    print(f"Estimated Monthly Rent: ₹{predicted_rent:,.2f}")
    print("==============================")


# ==============================
# MAIN MENU
# ==============================

def main():

    while True:

        print("\n================================")
        print("   HOUSE RENT PREDICTION SYSTEM")
        print("================================")
        print("1. Train Model")
        print("2. Predict House Rent")
        print("3. Exit")

        choice = input("\nEnter your choice: ")

        if choice == '1':
            train_model()

        elif choice == '2':
            predict_rent()

        elif choice == '3':
            print("\nThank you!")
            break

        else:
            print("\nInvalid choice. Try again.")


if __name__ == "__main__":
    main()
