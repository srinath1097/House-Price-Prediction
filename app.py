
import streamlit as st
import joblib
import pandas as pd
from pathlib import Path

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "house_price_prediction_model.pkl"


# ==================================================
# 2. LOAD TRAINED MODEL
# ==================================================

@st.cache_resource
def load_model():

    package = joblib.load(MODEL_PATH)

    return package


try:

    package = load_model()

    model = package["model"]
    feature_columns = package["feature_columns"]
    default_input = package["default_input"]
    model_name = package["model_name"]

except Exception as e:

    st.error(f"Model loading failed: {e}")
    st.stop()


# ==================================================
# 3. APPLICATION HEADER
# ==================================================

st.title("🏠 House Price Prediction System")

st.write(
    "Estimate house prices using Machine Learning."
)

col1, col2, col3 = st.columns(3)

col1.metric("Selected Model", model_name)
col2.metric("Total Model Features", len(feature_columns))
col3.metric("Customer Input Fields", 9)

st.success("Machine Learning model loaded successfully!")

st.divider()


# ==================================================
# 4. HOUSE DETAILS FORM
# ==================================================

st.header("🏡 Enter Your House Details")

st.caption(
    "Enter the basic house information to estimate "
    "the property's selling price."
)

# Get actual neighborhood categories from fitted encoder
preprocessor = model.named_steps["preprocessor"]

categorical_transformer = (
    preprocessor.named_transformers_["cat"]
)

encoder = next(
    step
    for step in categorical_transformer.named_steps.values()
    if hasattr(step, "categories_")
)

neighborhood_index = feature_columns.index("Neighborhood")

neighborhood_options = list(
    encoder.categories_[
        list(
            next(
                columns
                for name, transformer, columns
                in preprocessor.transformers_
                if name == "cat"
            )
        ).index("Neighborhood")
    ]
)

neighborhood_options = [
    str(value)
    for value in neighborhood_options
    if pd.notna(value)
]

# Form

with st.form("house_prediction_form"):

    col1, col2, col3 = st.columns(3)

    with col1:

        neighborhood = st.selectbox(
            "Neighborhood",
            options=neighborhood_options
        )

        living_area = st.number_input(
            "Living Area (sq ft)",
            min_value=100,
            max_value=10000,
            value=1500,
            step=100
        )

        lot_area = st.number_input(
            "Lot Area (sq ft)",
            min_value=500,
            max_value=100000,
            value=8000,
            step=500
        )

    with col2:

        bedrooms = st.number_input(
            "Bedrooms",
            min_value=0,
            max_value=10,
            value=3,
            step=1
        )

        bathrooms = st.number_input(
            "Bathrooms",
            min_value=0,
            max_value=10,
            value=2,
            step=1
        )

        kitchens = st.number_input(
            "Kitchens",
            min_value=1,
            max_value=5,
            value=1,
            step=1
        )

    with col3:

        house_age = st.number_input(
            "House Age (Years)",
            min_value=0,
            max_value=150,
            value=20,
            step=1
        )

        quality = st.slider(
            "Overall Quality",
            min_value=1,
            max_value=10,
            value=6
        )

        garage_capacity = st.number_input(
            "Garage Capacity (Cars)",
            min_value=0,
            max_value=5,
            value=2,
            step=1
        )

    predict_button = st.form_submit_button(
        "🔍 Predict House Price",
        use_container_width=True
    )


# ==================================================
# 5. PREPARE MODEL INPUT
# ==================================================

if predict_button:

    try:

        # Start with all 83 default features
        input_data = default_input.copy()

        # Apply customer inputs
        input_data["Neighborhood"] = neighborhood

        input_data["GrLivArea"] = living_area
        input_data["LotArea"] = lot_area

        input_data["BedroomAbvGr"] = bedrooms
        input_data["KitchenAbvGr"] = kitchens

        input_data["OverallQual"] = quality
        input_data["GarageCars"] = garage_capacity

        # Bathroom input
        input_data["FullBath"] = bathrooms
        input_data["HalfBath"] = 0

        # Calculate house age using the default sale year
        sale_year = int(input_data["YrSold"])

        input_data["YearBuilt"] = sale_year - house_age

        # Recalculate engineered features
        input_data["HouseAge"] = (
            input_data["YrSold"] -
            input_data["YearBuilt"]
        )

        input_data["YearsSinceRemodel"] = (
            input_data["YrSold"] -
            input_data["YearRemodAdd"]
        )

        input_data["TotalBathrooms"] = (
            input_data["FullBath"] +
            0.5 * input_data["HalfBath"] +
            input_data["BsmtFullBath"] +
            0.5 * input_data["BsmtHalfBath"]
        )

        # Adjust above-ground floor area
        input_data["1stFlrSF"] = living_area
        input_data["2ndFlrSF"] = 0

        input_data["TotalSF"] = (
            input_data["TotalBsmtSF"] +
            input_data["1stFlrSF"] +
            input_data["2ndFlrSF"]
        )

        # Ensure correct feature order
        input_df = pd.DataFrame(
            [input_data]
        )[feature_columns]

        # ==================================================
        # 6. PREDICTION
        # ==================================================

        prediction = model.predict(input_df)[0]

        st.divider()

        st.header("🎯 House Price Prediction")

        st.metric(
            "Estimated House Price",
            f"${prediction:,.2f}"
        )

        st.success(
            "House price prediction completed successfully!"
        )

        # ==================================================
        # 7. CUSTOMER DETAILS
        # ==================================================

        st.subheader("📋 Submitted House Details")

        summary = {
            "Neighborhood": neighborhood,
            "Living Area (sq ft)": living_area,
            "Lot Area (sq ft)": lot_area,
            "Bedrooms": bedrooms,
            "Bathrooms": bathrooms,
            "Kitchens": kitchens,
            "House Age": house_age,
            "Overall Quality": quality,
            "Garage Capacity": garage_capacity
        }

        st.dataframe(
            pd.DataFrame(
                list(summary.items()),
                columns=["House Details", "Value"]
            ),
            use_container_width=True,
            hide_index=True
        )

    except Exception as e:

        st.error(f"Prediction failed: {e}")


# ==================================================
# 8. FOOTER
# ==================================================

st.divider()

st.caption(
    "PRCP-1020 | Advanced House Price Prediction "
    "| Gradient Boosting | Streamlit"
)
