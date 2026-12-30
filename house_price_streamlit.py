# =====================================================
# Project Title: House Price Prediction
# =====================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# =====================================================
# Language Strings
# =====================================================
LANG = {
    'English': {
        'title'         : '🏠 House Price Prediction',
        'subtitle'      : 'Predict California house prices using Machine Learning',
        'sidebar_title' : '🔧 Input House Features',
        'predict_btn'   : '🔍 Predict Price',
        'rf_label'      : 'Random Forest Prediction',
        'lr_label'      : 'Linear Regression Prediction',
        'metrics_title' : '📊 Model Performance',
        'warning'       : (
            "⚠️ **WARNING:** This is an estimate only. "
            "Please consult a real estate expert for accurate pricing. "
            "Do not make financial decisions based solely on this prediction."
        ),
        'ocean_label'   : 'Ocean Proximity',
        'feature_title' : '📌 Feature Importance',
        'actual_pred'   : '📈 Actual vs Predicted',
        'best_model'    : '✅ Best Model',
        'explains'      : 'This model explains',
        'of_variation'  : 'of house price variation.',
    },
    'العربية': {
        'title'         : '🏠 توقع سعر المنزل',
        'subtitle'      : 'تنبؤ بأسعار المنازل في كاليفورنيا باستخدام تعلم الآلة',
        'sidebar_title' : '🔧 أدخل بيانات المنزل',
        'predict_btn'   : '🔍 توقع السعر',
        'rf_label'      : 'توقع Random Forest',
        'lr_label'      : 'توقع Linear Regression',
        'metrics_title' : '📊 أداء النموذج',
        'warning'       : (
            "⚠️ **تحذير:** هذا تقدير فقط وليس سعراً نهائياً. "
            "يُرجى استشارة خبير عقاري للحصول على تسعير دقيق. "
            "لا تتخذ قرارات مالية بناءً على هذه النتيجة وحدها."
        ),
        'ocean_label'   : 'القرب من المحيط',
        'feature_title' : '📌 أهمية الخصائص',
        'actual_pred'   : '📈 القيم الحقيقية مقابل المتوقعة',
        'best_model'    : '✅ أفضل نموذج',
        'explains'      : 'هذا النموذج يفسر',
        'of_variation'  : 'من التباين في أسعار المنازل.',
    }
}

# =====================================================
# Load & Train Model (cached for speed)
# =====================================================
@st.cache_resource
def load_and_train():
    df = pd.read_csv("housing.csv")

    # Handle missing values
    df['total_bedrooms'] = df['total_bedrooms'].fillna(df['total_bedrooms'].median())

    # Remove outliers
    def remove_outliers_iqr(df, cols):
        for col in cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            df = df[(df[col] >= Q1 - 1.5*IQR) & (df[col] <= Q3 + 1.5*IQR)]
        return df

    cols = ["longitude", "latitude", "total_rooms", "median_house_value",
            "total_bedrooms", "population", "households", "median_income"]
    df_clean = remove_outliers_iqr(df.copy(), cols)

    # Features & target
    x = df_clean.drop("median_house_value", axis=1)
    y = df_clean["median_house_value"]
    x = pd.get_dummies(x, columns=["ocean_proximity"])

    # Split
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42
    )

    # Scale
    scaler = StandardScaler()
    x_train_scaled = pd.DataFrame(scaler.fit_transform(x_train), columns=x_train.columns)
    x_test_scaled  = pd.DataFrame(scaler.transform(x_test),      columns=x_test.columns)

    # Train models
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model.fit(x_train_scaled, y_train)

    lr_model = LinearRegression()
    lr_model.fit(x_train_scaled, y_train)

    # Evaluate
    y_pred_rf = rf_model.predict(x_test_scaled)
    y_pred_lr = lr_model.predict(x_test_scaled)

    metrics = {
        'rf': {
            'mae' : mean_absolute_error(y_test, y_pred_rf),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred_rf)),
            'r2'  : r2_score(y_test, y_pred_rf),
        },
        'lr': {
            'mae' : mean_absolute_error(y_test, y_pred_lr),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred_lr)),
            'r2'  : r2_score(y_test, y_pred_lr),
        },
        'y_test'    : y_test,
        'y_pred_rf' : y_pred_rf,
        'y_pred_lr' : y_pred_lr,
    }

    return rf_model, lr_model, scaler, x_train.columns, metrics

# =====================================================
# Main App
# =====================================================
def main():
    # Language selector
    lang_choice = st.sidebar.selectbox('🌐 Language / اللغة', ['English', 'العربية'])
    L = LANG[lang_choice]

    # Page config
    st.title(L['title'])
    st.markdown(f"*{L['subtitle']}*")
    st.divider()

    # Load model
    with st.spinner('Loading model...'):
        rf_model, lr_model, scaler, x_columns, metrics = load_and_train()

    # =====================================================
    # Sidebar - User Inputs
    # =====================================================
    st.sidebar.header(L['sidebar_title'])

    longitude          = st.sidebar.slider('Longitude',           -124.0, -114.0, -119.0, 0.01)
    latitude           = st.sidebar.slider('Latitude',              32.0,   42.0,   36.0, 0.01)
    housing_median_age = st.sidebar.slider('Housing Median Age',     1,      52,     20)
    total_rooms        = st.sidebar.number_input('Total Rooms',      100,  10000,  2000)
    total_bedrooms     = st.sidebar.number_input('Total Bedrooms',    10,   2000,   400)
    population         = st.sidebar.number_input('Population',        10,  10000,  1000)
    households         = st.sidebar.number_input('Households',        10,   2000,   400)
    median_income      = st.sidebar.slider('Median Income',          0.5,   15.0,   4.0, 0.1)

    ocean_options = ['<1H OCEAN', 'INLAND', 'NEAR BAY', 'NEAR OCEAN', 'ISLAND']
    ocean_proximity = st.sidebar.selectbox(L['ocean_label'], ocean_options)

    # =====================================================
    # Predict Button
    # =====================================================
    if st.sidebar.button(L['predict_btn'], use_container_width=True):
        new_data = {col: 0.0 for col in x_columns}
        new_data['longitude']          = longitude
        new_data['latitude']           = latitude
        new_data['housing_median_age'] = housing_median_age
        new_data['total_rooms']        = total_rooms
        new_data['total_bedrooms']     = total_bedrooms
        new_data['population']         = population
        new_data['households']         = households
        new_data['median_income']      = median_income

        ocean_key = 'ocean_proximity_' + ocean_proximity
        if ocean_key in x_columns:
            new_data[ocean_key] = 1.0

        new_df        = pd.DataFrame([new_data], columns=x_columns)
        new_df_scaled = scaler.transform(new_df)

        rf_pred = rf_model.predict(new_df_scaled)[0]
        lr_pred = lr_model.predict(new_df_scaled)[0]

        # Results
        col1, col2 = st.columns(2)
        with col1:
            st.success(f"🌲 {L['rf_label']}")
            st.metric(label='', value=f"${rf_pred:,.0f}")
        with col2:
            st.info(f"📉 {L['lr_label']}")
            st.metric(label='', value=f"${lr_pred:,.0f}")

        # Warning
        st.warning(L['warning'])
        st.divider()

    # =====================================================
    # Model Performance Metrics
    # =====================================================
    st.subheader(L['metrics_title'])

    col1, col2, col3 = st.columns(3)
    col1.metric("RF - MAE",    f"${metrics['rf']['mae']:,.0f}")
    col2.metric("RF - RMSE",   f"${metrics['rf']['rmse']:,.0f}")
    col3.metric("RF - R²",     f"{metrics['rf']['r2']:.4f}")

    col4, col5, col6 = st.columns(3)
    col4.metric("LR - MAE",    f"${metrics['lr']['mae']:,.0f}")
    col5.metric("LR - RMSE",   f"${metrics['lr']['rmse']:,.0f}")
    col6.metric("LR - R²",     f"{metrics['lr']['r2']:.4f}")

    # Best model summary
    best      = 'Random Forest' if metrics['rf']['r2'] > metrics['lr']['r2'] else 'Linear Regression'
    best_r2   = max(metrics['rf']['r2'], metrics['lr']['r2'])
    st.success(f"{L['best_model']}: **{best}** — {L['explains']} **{best_r2*100:.1f}%** {L['of_variation']}")
    st.divider()

    # =====================================================
    # Feature Importance Chart
    # =====================================================
    st.subheader(L['feature_title'])
    importances = rf_model.feature_importances_
    feat_df = pd.DataFrame({
        'Feature'   : x_columns,
        'Importance': importances
    }).sort_values('Importance', ascending=False).head(10)

    fig1, ax1 = plt.subplots(figsize=(10, 6))
    sns.barplot(x='Importance', y='Feature', data=feat_df, palette='viridis', ax=ax1)
    ax1.set_title('Top 10 Feature Importances - Random Forest')
    st.pyplot(fig1)
    st.divider()

    # =====================================================
    # Actual vs Predicted Chart
    # =====================================================
    st.subheader(L['actual_pred'])
    fig2, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].scatter(metrics['y_test'], metrics['y_pred_rf'], alpha=0.3, color='steelblue')
    axes[0].plot([metrics['y_test'].min(), metrics['y_test'].max()],
                 [metrics['y_test'].min(), metrics['y_test'].max()], 'r--', lw=2)
    axes[0].set_title(f"Random Forest | R²={metrics['rf']['r2']:.4f}")
    axes[0].set_xlabel('Actual Price')
    axes[0].set_ylabel('Predicted Price')

    axes[1].scatter(metrics['y_test'], metrics['y_pred_lr'], alpha=0.3, color='darkorange')
    axes[1].plot([metrics['y_test'].min(), metrics['y_test'].max()],
                 [metrics['y_test'].min(), metrics['y_test'].max()], 'r--', lw=2)
    axes[1].set_title(f"Linear Regression | R²={metrics['lr']['r2']:.4f}")
    axes[1].set_xlabel('Actual Price')
    axes[1].set_ylabel('Predicted Price')

    plt.tight_layout()
    st.pyplot(fig2)

if __name__ == '__main__':
    main()
