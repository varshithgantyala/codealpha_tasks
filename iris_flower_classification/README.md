# Iris Flower Classification

## 1. Project Objective
The goal of this project is to develop and evaluate a machine learning model capable of accurately classifying Iris flower species. Using the famous Iris dataset, this project serves as a classic introduction to solving multi-class classification problems.

## 2. Dataset
This project uses the well-known "Iris" dataset, which contains 150 samples from three species of Iris flowers: **Setosa**, **Versicolor**, and **Virginica**.

Each sample includes the following four features:
* Sepal Length (cm)
* Sepal Width (cm)
* Petal Length (cm)
* Petal Width (cm)

The dataset is located in the `.csv` file.

## 3. Methodology & Approach
The classification task was approached using a standard machine learning pipeline:

1.  **Data Loading**: The Iris dataset was loaded into a Pandas DataFrame.
2.  **Exploratory Data Analysis (EDA)**: The dataset was analyzed to understand the relationships between features and the target variable (species). Visualizations like pair plots and box plots were created using Matplotlib and Seaborn to highlight these relationships.
3.  **Model Training**: Classification algorithms such as **Logistic Regression** and **K-Nearest Neighbors (KNN)** were implemented using the Scikit-learn library.
4.  **Model Evaluation**: The model's performance was assessed using key classification metrics, including **accuracy** and a **confusion matrix**, to understand its effectiveness in distinguishing between the three flower species.
5.  **Conclusion**: The results were analyzed to select the best-performing model for this classification task.

## 4. Tools and Libraries
* **Python**:The core programming language used.
* **Pandas**: For data manipulation and analysis.
* **Matplotlib & Seaborn**: For data visualization.
* **Scikit-learn**: For model implementation and evaluation
* **Jupyter Notebook**: As the primary environment for coding and analysis.

## 5. Project Structure
The project directory is set up as follows:

* **📝 Jupyter Notebook (`.py`)**: Contains all the Python code, detailed analysis, and visualizations.
* **📊 Datasets**: Includes the `Iris.csv` data file.
* **📄 README.md**: This file, providing a summary of the project.

## 6. How to Run
To run this project:
1.  Make sure you have Python and the necessary libraries installed (`pip install pandas matplotlib seaborn scikit-learn`).
2.  Clone the repository.
3.  Navigate to the project folder and open the Jupyter Notebook to see the code and analysis.