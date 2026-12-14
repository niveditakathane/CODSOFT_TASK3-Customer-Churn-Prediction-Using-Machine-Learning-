import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
df=pd.read_csv('Churn_Modelling.csv')
print(df.head(5))
print(df.info())
print(df.describe())
print(df.isnull().sum())
print(df.duplicated().sum())
print(df.shape)
print(df.columns)
df.drop(['RowNumber', 'CustomerId', 'Surname'],
        axis=1, inplace=True)

print(df.head())
print("New Shape:", df.shape)
print(df.columns)
# Count customers who exited and stayed

print(df['Exited'].value_counts())

# Visualize customer churn

sns.countplot(x='Exited', data=df)
plt.title('Customer Churn Distribution')
plt.xlabel('Exited (0 = Stayed, 1 = Left)')
plt.ylabel('Number of Customers')
plt.show()
print(df.groupby('Gender')['Exited'].value_counts())

sns.countplot(x='Gender', hue='Exited', data=df)

plt.title('Customer Churn by Gender')
plt.xlabel('Gender')
plt.ylabel('Number of Customers')
plt.show()
print(df.groupby('Geography')['Exited'].value_counts())

sns.countplot(x='Geography', hue='Exited', data=df)

plt.title('Customer Churn by Geography')
plt.xlabel('Geography')
plt.ylabel('Number of Customers')
plt.show()
plt.figure(figsize=(8,5))

sns.histplot(data=df, x='Age', hue='Exited',
             bins=30, kde=True)

plt.title('Customer Churn by Age')
plt.xlabel('Age')
plt.ylabel('Count')

plt.show()
df['AgeGroup'] = pd.cut(
    df['Age'],
    bins=[18, 30, 40, 50, 60, 100],
    labels=['18-30', '31-40', '41-50', '51-60', '60+']
)

print(df.groupby('AgeGroup', observed=False)['Exited'].value_counts())

plt.figure(figsize=(8,5))

sns.countplot(x='AgeGroup', hue='Exited', data=df)

plt.title('Customer Churn by Age Group')
plt.xlabel('Age Group')
plt.ylabel('Number of Customers')
plt.show()
print(df.groupby('IsActiveMember')['Exited'].value_counts())

plt.figure(figsize=(7,5))

sns.countplot(x='IsActiveMember', hue='Exited', data=df)

plt.title('Customer Churn by Active Membership')
plt.xlabel('Active Member (0 = No, 1 = Yes)')
plt.ylabel('Number of Customers')

plt.show()
print(df.groupby('NumOfProducts')['Exited'].value_counts())

plt.figure(figsize=(8,5))

sns.countplot(x='NumOfProducts', hue='Exited', data=df)

plt.title('Customer Churn by Number of Products')
plt.xlabel('Number of Products')
plt.ylabel('Number of Customers')

plt.show()
plt.figure(figsize=(8,5))

sns.boxplot(x='Exited', y='CreditScore', data=df)

plt.title('Credit Score vs Customer Churn')
plt.xlabel('Exited (0 = Stayed, 1 = Left)')
plt.ylabel('Credit Score')

plt.show()
plt.figure(figsize=(8,5))

sns.boxplot(x='Exited', y='Balance', data=df)

plt.title('Account Balance vs Customer Churn')
plt.xlabel('Exited (0 = Stayed, 1 = Left)')
plt.ylabel('Account Balance')

plt.show()
plt.figure(figsize=(8,5))

sns.countplot(x='Tenure', hue='Exited', data=df)

plt.title('Customer Churn by Tenure')
plt.xlabel('Tenure (Years)')
plt.ylabel('Number of Customers')

plt.show()
print(df.select_dtypes(include='object').columns)
df = pd.get_dummies(df, columns=['Geography', 'Gender'], drop_first=True)

print(df.head())
print(df.shape)
print(df.dtypes)
df.drop('AgeGroup', axis=1, inplace=True)
from sklearn.model_selection import train_test_split

X = df.drop('Exited', axis=1)
y = df['Exited']

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)
print("Training target:", y_train.shape)
print("Testing target:", y_test.shape)
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

# Select numerical columns for scaling
num_cols = [
    'CreditScore',
    'Age',
    'Tenure',
    'Balance',
    'NumOfProducts',
    'EstimatedSalary'
]

# Fit only on training data
X_train = X_train.copy()
X_test = X_test.copy()

X_train[num_cols] = scaler.fit_transform(X_train[num_cols])

X_test[num_cols] = scaler.transform(X_test[num_cols])

print("Feature scaling completed!")

print(X_train.head())
print(X_test.head())
from sklearn.linear_model import LogisticRegression
lr_model = LogisticRegression()

lr_model.fit(X_train, y_train)

print("Logistic Regression model trained successfully!")
y_pred_lr = lr_model.predict(X_test)

print(y_pred_lr[:20])
from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, y_pred_lr)

print("Logistic Regression Accuracy:", accuracy)
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay

print("Classification Report:")
print(classification_report(y_test, y_pred_lr))

cm = confusion_matrix(y_test, y_pred_lr)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=['Stayed', 'Exited']
)

disp.plot(cmap='Blues')
plt.title('Logistic Regression Confusion Matrix')
plt.show()
from sklearn.ensemble import RandomForestClassifier

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

print("Random Forest model trained successfully!")
y_pred_rf = rf_model.predict(X_test)
rf_accuracy = accuracy_score(y_test, y_pred_rf)

print("Random Forest Accuracy:", rf_accuracy)
print(classification_report(y_test, y_pred_rf))

cm_rf = confusion_matrix(y_test, y_pred_rf)

ConfusionMatrixDisplay(
    confusion_matrix=cm_rf,
    display_labels=['Stayed', 'Exited']
).plot(cmap='Greens')

plt.title('Random Forest Confusion Matrix')
plt.show()
from sklearn.ensemble import GradientBoostingClassifier

gb_model = GradientBoostingClassifier(random_state=42)

gb_model.fit(X_train, y_train)

print("Gradient Boosting trained successfully!")
y_pred_gb = gb_model.predict(X_test)
gb_accuracy = accuracy_score(y_test, y_pred_gb)

print("Gradient Boosting Accuracy:", gb_accuracy)
print(classification_report(y_test, y_pred_gb))

cm_gb = confusion_matrix(y_test, y_pred_gb)

ConfusionMatrixDisplay(
    confusion_matrix=cm_gb,
    display_labels=['Stayed', 'Exited']
).plot(cmap='Oranges')

plt.title('Gradient Boosting Confusion Matrix')
plt.show()
# Get feature importance
importance = gb_model.feature_importances_

feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': importance
})

# Sort in descending order
feature_importance = feature_importance.sort_values(
    by='Importance', ascending=False
)

print(feature_importance)

# Visualize feature importance
plt.figure(figsize=(10,6))

sns.barplot(
    x='Importance',
    y='Feature',
    data=feature_importance
)

plt.title('Feature Importance - Gradient Boosting')
plt.xlabel('Importance')
plt.ylabel('Features')
plt.show()
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

cm = confusion_matrix(y_test, y_pred_gb)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=['Not Exited', 'Exited']
)

disp.plot(cmap='Blues')
plt.title('Confusion Matrix - Gradient Boosting')
plt.show()
models = ['Logistic Regression', 'Random Forest', 'Gradient Boosting']
accuracies = [0.808, 0.864, 0.870]

plt.figure(figsize=(8, 5))
sns.barplot(x=models, y=accuracies)

plt.title('Model Accuracy Comparison')
plt.xlabel('Machine Learning Models')
plt.ylabel('Accuracy')
plt.ylim(0, 1)

plt.show()
import joblib
joblib.dump(gb_model, 'churn_model.pkl')
joblib.dump(scaler, 'scaler.pkl')

print("Model and scaler saved successfully!")