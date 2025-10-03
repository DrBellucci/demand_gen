import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier
from xgboost import XGBRegressor
from sklearn import metrics
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix 
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn import preprocessing


def regressor_test(X_train: pd.DataFrame, y_train: pd.DataFrame, test_train_size: float):

    X = X_train
    y = y_train
    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size = test_train_size, random_state = 42)

    model_pipeline = [KNeighborsRegressor(),DecisionTreeRegressor(),RandomForestRegressor(), XGBRegressor()]

    model_list = ['KNN', 'Decision Tree', 'Random Forest', 'XGBoost']
    r2_list = []
    mpe_list = []

    for x in list(range(0,len(model_pipeline))):
        model_str = str(model_list[x])
        model = model_pipeline[x]
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        r2 = round(r2_score(y_test, y_pred),2)
        r2_list.append(r2)
        mpe = round(mean_squared_error(y_test, y_pred),2)
        mpe_list.append(mpe)
        plt.scatter(y_test,y_pred, label = f"r2: {r2}, mse: {mpe}")
        plt.title(f'{model_str}')
        plt.legend()
        plt.show()

    result_df = pd.DataFrame({'Model':model_list, 'R2':r2_list, 'Mean Square Error': mpe_list})

    return result_df
    return fig


def classifier_test(X_train: pd.DataFrame, y_train: pd.DataFrame, test_train_size: float):

    X = X_train
    y = y_train
    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size = test_train_size, random_state = 42)

    model_pipeline = [LogisticRegression(solver='liblinear'),SVC(),KNeighborsClassifier(),DecisionTreeClassifier(),RandomForestClassifier(),GaussianNB(), XGBClassifier()]

    model_list = ['Logistic Regression', 'SVM', 'KNN', 'Decision Tree', 'Random Forest', 'Naive Bayes', 'XGBoost']
    acc_list = []
    auc_list = []
    cm_list = []

    for model in model_pipeline:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc_list.append(metrics.accuracy_score(y_test,y_pred))
        fpr, tpr, _thresholds = metrics.roc_curve(y_test,y_pred)
        auc_list.append(round(metrics.auc(fpr, tpr),2))
        cm_list.append(confusion_matrix(y_test,y_pred))
    
    result_df = pd.DataFrame({'Model':model_list, 'Acuracy':acc_list, 'AUC': auc_list})

    fig = plt.figure(figsize = (18,10))
    for i in range (len(cm_list)):
        cm = cm_list[i]
        model = model_list[i]
        sub = fig.add_subplot(2,4,i+1).set_title(model)
        cm_plot = sns.heatmap(cm, annot= True, cmap = 'Blues_r')
        cm_plot.set_xlabel('Predicted Values')
        cm_plot.set_ylabel('Actual Values')

    return result_df
    return fig


def classifier_predict(model: str, X_train: pd.DataFrame, y_train: pd.DataFrame, X_total: pd.DataFrame):
    if model == 'Random Forest':
        rfc = RandomForestClassifier()
        rfc.fit(X_train, y_train)
        y_prob = rfc.predict_proba(X_total)
    elif model == 'Logistic Regression':
        lr = LogisticRegression(solver='liblinear')
        lr.fit(X_train, y_train)
        y_prob = lr.predict_proba(X_total)
    elif model == 'SVC':
        svc = SVC(probability=True)
        svc.fit(X_train, y_train)
        y_prob = svc.predict_proba(X_total)
    elif model == 'KNN':
        knn = KNeighborsClassifier()
        knn.fit(X_train, y_train)
        y_prob = knn.predict_proba(X_total)
    elif model == 'Decision Tree':
        dt = DecisionTreeClassifier()
        dt.fit(X_train, y_train)
        y_prob = dt.predict_proba(X_total)
    elif model == 'Naive Bayes':
        nb = GaussianNB()
        nb.fit(X_train, y_train)
        y_prob = nb.predict_proba(X_total)
    elif model == 'XGBoost':
        bst = XGBClassifier()
        bst.fit(X_train, y_train)
        y_prob = bst.predict_proba(X_total)
    y_prob_df = pd.DataFrame(y_prob)
    y_prob_df = y_prob_df.rename(columns = {0:'Probability of 0', 1: 'Probability of 1'})
    y_prob_df['Probability of 0'] = round(100*y_prob_df['Probability of 0'])
    y_prob_df['Probability of 1'] = round(100 *y_prob_df['Probability of 1'])
    X_total['Probability of 0'] = y_prob_df['Probability of 0']
    X_total['Probability of 1'] = y_prob_df['Probability of 1']

    return X_total

def forest_feature_importance_mdi(X_train: pd.DataFrame, y_train: pd.DataFrame):
    
    feature_names = list(X_train)
    forest = RandomForestClassifier()
    forest.fit(X_train, y_train)

    importances = forest.feature_importances_
    std = np.std([tree.feature_importances_ for tree in forest.estimators_], axis=0)

    forest_importances = pd.Series(importances, index=feature_names)
    forest_importances = pd.DataFrame(forest_importances)
    forest_importances = forest_importances.rename(columns = {0:'Mean decrease in impurity'})
    forest_importances = forest_importances.sort_values('Mean decrease in impurity',ascending = False).head(15).reset_index()
    forest_importances = forest_importances.rename(columns = {'index': 'feature'})

    fig = plt.figure(figsize = (18,10))
    plt.bar(forest_importances['feature'], forest_importances['Mean decrease in impurity'], label = 'MDI', color = 'red')
    plt.xlabel('Feature', size = 14)
    plt.ylabel('MDI', size = 14)
    plt.title('Feature importances using MDI', size = 16)
    plt.xticks(rotation = 90)
    plt.legend()
    plt.tight_layout()
    plt.show()

    return forest_importances

def feature_importance_graph(model: str, X_train: pd.DataFrame, y_train: pd.DataFrame):
    # Create a Gaussian Classifier
    if model == 'Random Forest':
        model = RandomForestClassifier()
    elif model == 'XGBoost':
        model = XGBClassifier()

    # Train the model using the training sets y_pred=clf.predict(X_test)
    model.fit(X_train, y_train)

    feature_imp1 = pd.Series(model.feature_importances_,index=X_train.columns).sort_values(ascending=False)

    plt.figure(figsize=(15,20))

    # Creating a bar plot
    sns.barplot(x=feature_imp1, y=feature_imp1.index)

    # Add labels to your graph
    plt.xlabel('Feature Importance Score')
    plt.ylabel('Features')
    plt.title("Visualizing Important Features")
    plt.legend()
    plt.show()

