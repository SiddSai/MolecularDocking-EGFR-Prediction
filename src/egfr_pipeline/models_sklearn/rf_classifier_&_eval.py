from sklearn.metrics import accuracy_score, roc_auc_score, classification_report

def evaluate_classifier(model, X_test, y_test):

    # Predict on test data
    y_pred = best_rf.predict(X_test)
    y_proba = best_rf.predict_proba(X_test)[:, 1]

    # Calculate accuracy and generate classification report
    acc = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)
    print("Test Accuracy:", acc)
    print("Test ROC AUC:", roc_auc)
    print(classification_report(y_test, y_pred))
    return acc, roc_auc