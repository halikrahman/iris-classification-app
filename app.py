import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

# Set page config
st.set_page_config(
    page_title="Iris Species Classifier",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load model and data
@st.cache_resource
def load_model():
    with open('model/iris_model.pkl', 'rb') as f:
        model = pickle.load(f)
    return model

@st.cache_data
def load_data():
    df = pd.read_csv('data/iris.csv')
    test_data = pd.read_csv('data/test_data.csv')
    return df, test_data

model = load_model()
df, test_data = load_data()

# Sidebar navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Home", "Data Exploration", "Visualizations", "Model Prediction", "Model Performance"])

# Home Page
if page == "Home":
    st.title("🌸 Iris Species Classification App")
    st.image("data/dataset-cover.jpg", width=400)
    
    st.markdown("""
    ## About this App
    This interactive web application allows you to:
    - Explore the famous Iris dataset
    - Visualize the relationships between different flower features
    - Predict the species of an Iris flower based on its measurements
    
    ## Dataset Information
    The Iris dataset contains measurements for 150 iris flowers from three different species:
    - Iris setosa
    - Iris versicolor
    - Iris virginica
    
    The four features measured for each flower are:
    - Sepal length (cm)
    - Sepal width (cm)
    - Petal length (cm)
    - Petal width (cm)
    """)

# Data Exploration Page
elif page == "Data Exploration":
    st.title("Data Exploration")
    
    st.subheader("Dataset Overview")
    st.write(f"Shape of dataset: {df.shape}")
    st.write("First 5 rows:")
    st.dataframe(df.head())
    
    st.subheader("Data Description")
    st.write(df.describe())
    
    st.subheader("Filter Data")
    col1, col2 = st.columns(2)
    
    with col1:
        species_filter = st.multiselect(
            "Select species to display",
            options=df['species'].unique(),
            default=df['species'].unique()
        )
    
    with col2:
        feature_filter = st.multiselect(
            "Select features to display",
            options=df.columns[:-1],
            default=df.columns[:-1]
        )
    
    filtered_df = df[df['species'].isin(species_filter)][feature_filter + ['species']]
    st.dataframe(filtered_df)

# Visualizations Page
elif page == "Visualizations":
    st.title("Data Visualizations")
    
    st.subheader("Pair Plot")
    fig = px.scatter_matrix(
        df,
        dimensions=df.columns[:-1],
        color="species",
        title="Iris Dataset Pair Plot"
    )
    st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("Feature Distribution by Species")
    feature = st.selectbox(
        "Select a feature to visualize",
        options=df.columns[:-1]
    )
    
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(data=df, x='species', y=feature, ax=ax)
    st.pyplot(fig)
    
    st.subheader("Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(df.drop('species', axis=1).corr(), annot=True, cmap='coolwarm', ax=ax)
    st.pyplot(fig)

# Model Prediction Page
elif page == "Model Prediction":
    st.title("Iris Species Prediction")
    
    st.markdown("""
    Enter the measurements of an Iris flower to predict its species.
    The model will predict whether it's Iris setosa, versicolor, or virginica.
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        sepal_length = st.slider(
            "Sepal Length (cm)",
            min_value=4.0,
            max_value=8.0,
            value=5.8,
            step=0.1
        )
        sepal_width = st.slider(
            "Sepal Width (cm)",
            min_value=2.0,
            max_value=4.5,
            value=3.0,
            step=0.1
        )
    
    with col2:
        petal_length = st.slider(
            "Petal Length (cm)",
            min_value=1.0,
            max_value=7.0,
            value=4.0,
            step=0.1
        )
        petal_width = st.slider(
            "Petal Width (cm)",
            min_value=0.1,
            max_value=2.5,
            value=1.2,
            step=0.1
        )
    
    # Make prediction
    input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    prediction = model.predict(input_data)
    probabilities = model.predict_proba(input_data)[0]
    
    st.subheader("Prediction Result")
    st.success(f"The predicted species is **{prediction[0]}**")
    
    st.subheader("Prediction Confidence")
    for i, species in enumerate(model.classes_):
        st.write(f"{species}: {probabilities[i]*100:.1f}%")
    
    # Visualize probabilities
    prob_df = pd.DataFrame({
        'Species': model.classes_,
        'Probability': probabilities
    })
    fig = px.bar(
        prob_df,
        x='Species',
        y='Probability',
        color='Species',
        title='Prediction Probabilities'
    )
    st.plotly_chart(fig, use_container_width=True)

# Model Performance Page
elif page == "Model Performance":
    st.title("Model Performance Evaluation")
    
    st.subheader("Test Set Performance")
    X_test = test_data.drop('species', axis=1)
    y_test = test_data['species']
    y_pred = model.predict(X_test)
    accuracy = model.score(X_test, y_test)
    
    st.write(f"Accuracy on test set: {accuracy:.2f}")
    
    st.subheader("Classification Report")
    from sklearn.metrics import classification_report
    report = classification_report(y_test, y_pred, output_dict=True)
    st.dataframe(pd.DataFrame(report).transpose())
    
    st.subheader("Confusion Matrix")
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_test, y_pred)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=model.classes_,
        yticklabels=model.classes_,
        ax=ax
    )
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    st.pyplot(fig)

# Add footer
st.sidebar.markdown("---")
st.sidebar.markdown("Built with Streamlit")
