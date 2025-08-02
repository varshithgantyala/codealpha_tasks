import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report

# Make sure the filename matches the one you uploaded
df = pd.read_csv('/home/varshith/projects/codealpha_tasks/iris_flower_classification/Iris.csv')

# Display the first 5 rows
print("First 5 rows of the dataset:")
print(df.head())

# Display dataset information
print("\nDataset Information:")
df.info()

# Create a pairplot to visualize relationships between features, colored by species
sns.pairplot(df.drop('Id', axis=1), hue='Species', palette='viridis')
plt.suptitle('Pairplot of Iris Data Features', y=1.02)
plt.show()

# Drop the 'Id' column as it is not a feature
X = df.drop(['Id', 'Species'], axis=1)
y = df['Species']

# Split the data: 80% for training, 20% for testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("Data successfully split into training and testing sets.")
print(f"Training set size: {X_train.shape[0]} samples")
print(f"Testing set size: {X_test.shape[0]} samples")

# Initialize the K-Nearest Neighbors (KNN) classifier
knn = KNeighborsClassifier(n_neighbors=3)

# Train the model on the training data
knn.fit(X_train, y_train)

print("Machine learning model trained successfully.")

# Make predictions on the test data
y_pred = knn.predict(X_test)

# Calculate the accuracy of the model
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy * 100:.2f}%\n")

# Generate a detailed classification report
print("Classification Report:")
print(classification_report(y_test, y_pred))