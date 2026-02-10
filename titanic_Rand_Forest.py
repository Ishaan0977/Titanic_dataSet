# Model to predict survivals from Titanic dataset using random forest
from sklearn.ensemble import RandomForestClassifier,GradientBoostingClassifier
from sklearn.metrics import accuracy_score,roc_auc_score,precision_recall_curve,auc
import pandas as pd
from sklearn.model_selection import cross_val_score,GridSearchCV

df = pd.read_csv("/home/base/PycharmProjects/PythonProject/dataSet/titanic.csv")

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

# Train/Test split
train_fac = 0.8

# Shuffling the dataset
shuffled_df = df.sample(frac=1,random_state=42)

# Split index
split_index=int(len(df)*train_fac)

# Dividing train/test data
train_df=df.iloc[:split_index]
test_df=df.iloc[split_index:]

# Assigning the columns
X_train=train_df[features_cols].copy()
y_train=train_df[target_col].copy()

X_test=test_df[features_cols].copy()
y_test=test_df[target_col].copy()

# Dealing with the missing value    [Age,Embarked]
Age_median=X_train["Age"].median()
Embarked_mode=X_train["Embarked"].mode()[0]

X_train["Age"]=X_train["Age"].fillna(Age_median)
X_train["Embarked"]=X_train["Embarked"].fillna(Embarked_mode)

X_test["Age"]=X_test["Age"].fillna(Age_median)
X_test["Embarked"]=X_test["Embarked"].fillna(Embarked_mode)

# Categorial encoding
X_train_encoded=pd.get_dummies(
    X_train,
    columns=["Sex","Embarked"],
    drop_first=False
)

X_test_encoded=pd.get_dummies(
    X_test,
    columns=["Sex","Embarked"],
    drop_first=False
)

X_test_encoded=X_test_encoded.reindex(
    columns=X_train_encoded.columns,
    fill_value=0
)
# print(X_test_encoded.columns is X_train_encoded.columns)

# Initializing the model
# rf = RandomForestClassifier(
#     n_estimators=100,
#     max_depth=None,
#     min_samples_leaf=1,
#     random_state=42,
#     n_jobs=-1
# )

# gb = GradientBoostingClassifier(
#     n_estimators=100,
#     learning_rate=0.1,
#     max_depth=3,
#     random_state=42
# )
# gb.fit(X_train_encoded,y_train)

# Gradient Boosting using CV
# cv_scores_gb=cross_val_score(
#     gb,
#     X_train_encoded,
#     y_train,
#     cv=5,
#     scoring="accuracy"
# )
# print(cv_scores_gb.mean()

# Grid Searching CV
param_grid_rf={
    "max_depth":[None,4,6,8],
    "min_samples_leaf":[1,3,5,10]
}
grid_rf=GridSearchCV(
    estimator=RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ),
    param_grid=param_grid_rf,
    cv=5,
    n_jobs=-1
)
param_grid_gb={
    "n_estimators":[50,100,150],
    "learning_rate":[0.5,0.1,0.2],
    "max_depth":[2,3]
}

grid_gb=GridSearchCV(
    GradientBoostingClassifier(random_state=42),
    param_grid=param_grid_gb,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)
grid_gb.fit(X_train_encoded,y_train)
grid_rf.fit(X_train_encoded,y_train)

# # Finalizing the best rf
best_rf = grid_rf.best_estimator_
best_rf.fit(X_train_encoded,y_train)

best_rf_predict=best_rf.predict(X_test_encoded)
final_acc_rf=accuracy_score(y_test,best_rf_predict)

best_gb=grid_gb.best_estimator_
best_gb.fit(X_train_encoded,y_train)

best_gb_predict=best_gb.predict(X_test_encoded)
final_acc_gb=accuracy_score(y_test,best_gb_predict)

# print(final_acc_gb)
# print(final_acc_rf)

# Feature Importance
# gb_features_importance = pd.Series(
#     gb.feature_importances_,
#     index=X_train_encoded.columns
# ).sort_values(ascending=False)
#
# print(gb_features_importance)

# Roc-auc and PR scores
rf_probs = best_rf.predict_proba(X_test_encoded)[:,1]
gb_probs = best_gb.predict_proba(X_test_encoded)[:,1]

rf_roc_auc = roc_auc_score(y_test,rf_probs) # roc-auc score random forest
gb_roc_auc = roc_auc_score(y_test,gb_probs) # roc-auc score gradient boosting
print("ROC-AUC Score : \t",rf_roc_auc,gb_roc_auc,sep="\t")

precision_rf, recall_rf, _ = precision_recall_curve(y_test,rf_probs) # this function returns 3 values P,R,thresholds
                                                                     # we ignore it by using _ (space-holder)
pr_auc_rf = auc(recall_rf,precision_rf)

precision_gb, recall_gb , _ = precision_recall_curve(y_test,gb_probs)
pr_auc_gb = auc(recall_gb,precision_gb)

print("PR Score : ",pr_auc_rf,pr_auc_gb,sep="\t")
