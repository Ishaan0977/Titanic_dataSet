# Cleaning the Titanic Dataset
# Manual Hyperparameter Tuning using CV
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score

# ---- DATASET ----
df = pd.read_csv("/home/base/PycharmProjects/PythonProject/dataSet/titanic.csv")

# print(df.head())
# print(df.shape)
# print(df.columns)
# print(df.info())

# Defining the features and target explicitly
target_col="Survived"
features_cols=[
    "Pclass",
    "Sex",
    "Age",
    "SibSp",
    "Parch",
    "Embarked"
]

X = df[features_cols]
y = df[target_col]

# Train/Test split ratio 80/20
train_frac = 0.8

# Shuffling the dataset
shuffled_df = df.sample(frac=1,random_state=42)

# Computing Split index
split_index = int(len(shuffled_df)*train_frac)

# Splitting train and test rows
train_df = shuffled_df.iloc[:split_index]
test_df = shuffled_df.iloc[split_index:]

# Creating find training and test datasets
X_train = train_df[features_cols].copy()
y_train = train_df[target_col].copy()

X_test = test_df[features_cols].copy()
y_test = test_df[target_col].copy()

# Handling missing values

# print(X_train.isna().sum())
# print((X_train.isna().sum()/len(X_train))*100)

age_median = X_train["Age"].median()
embarked_mode = X_train["Embarked"].mode()[0]

X_train["Age"] = X_train["Age"].fillna(age_median)
X_train["Embarked"] = X_train["Embarked"].fillna(embarked_mode)

# Assigning the same computed values on trained dataset to test dataset

X_test["Age"] = X_test["Age"].fillna(age_median)
X_test["Embarked"] = X_test["Embarked"].fillna(embarked_mode)

# Categorial Encoding
# Encoding required for Sex , Embarked

X_train_encoded = pd.get_dummies(
    X_train,
    columns=["Sex","Embarked"],
    drop_first=False
)

# Applying the same computations to test data

X_test_encoded = pd.get_dummies(    # pd.get_dummies converts object type columns into one hot encoded numeric values
    X_test,                         # like Sex_male , Sex_female
    columns=["Sex","Embarked"],     # drop_first false = Sex_male , Sex_false if drop_first=true only Sex_male with 0/1
    drop_first=False                # values
)

X_test_encoded = X_test_encoded.reindex(
    columns=X_train_encoded.columns,
    fill_value=0
)

# Initializing the models

# Logistics Regression
log_reg = LogisticRegression(
    max_iter=1000,
    solver="lbfgs"  # Limited-memory BFGS
)

# Decision Tree
dec_tree = DecisionTreeClassifier(
    max_depth=4,
    min_samples_leaf=5,
    random_state=42
)

# Random Forest
rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Training the model
log_reg.fit(X_train_encoded,y_train)
dec_tree.fit(X_train_encoded,y_train)
rf.fit(X_train_encoded,y_train)

# Predicting the result

# Logistics Regression
y_pred_log = log_reg.predict(X_test_encoded)

# Decision Tree
y_pred_dec = dec_tree.predict(X_test_encoded)

# Random Forest
y_pred_rf = rf.predict(X_test_encoded)

# Evaluating the model

# Accuracy score

# Logistics Regression
accuracy_log = accuracy_score(y_test,y_pred_log)

# Decision Tree
accuracy_dec = accuracy_score(y_test,y_pred_dec)

# Random Forest
accuracy_rf = accuracy_score(y_test,y_pred_rf)

# Confusion matrix

# Logistics Regression
cm_log = confusion_matrix(y_test,y_pred_log)

# Decision Tree
cm_dec = confusion_matrix(y_test,y_pred_dec)

# Random Forest
cm_rf = confusion_matrix(y_test,y_pred_rf)

# Classification Report
print(classification_report(y_test,y_pred_log)) # Logistics Regression
print(classification_report(y_test,y_pred_dec)) # Decision Tree
print(classification_report(y_test,y_pred_rf)) # Random Forest