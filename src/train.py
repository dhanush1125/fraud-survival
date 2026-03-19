import pandas as pd
import numpy as np
import os
import gc
import datetime
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
import xgboost as xgb
import pickle

from .config import *
from .preprocess import load_and_preprocess

def train():
    try:
        X_train, X_test, y_train = load_and_preprocess()
    except FileNotFoundError as e:
        print(f"Data file missing: {e}. Please ensure Kaggle data is placed in the `data/` directory.")
        return

    cols = list( X_train.columns )
    cols.remove('TransactionDT')
    for c in ['D6','D7','D8','D9','D12','D13','D14', 'C3','M5','id_08','id_33', 'card4','id_07','id_14','id_21','id_30','id_32','id_34'] + ['id_'+str(x) for x in range(22,28)]:
        if c in cols:
            cols.remove(c)

    print("Generating Time group KFolds...")
    START_DATE = datetime.datetime.strptime('2017-11-30', '%Y-%m-%d')
    X_train['DT_M'] = X_train['TransactionDT'].apply(lambda x: (START_DATE + datetime.timedelta(seconds = x)))
    X_train['DT_M'] = (X_train['DT_M'].dt.year-2017)*12 + X_train['DT_M'].dt.month 

    X_test['DT_M'] = X_test['TransactionDT'].apply(lambda x: (START_DATE + datetime.timedelta(seconds = x)))
    X_test['DT_M'] = (X_test['DT_M'].dt.year-2017)*12 + X_test['DT_M'].dt.month 

    oof = np.zeros(len(X_train))
    preds = np.zeros(len(X_test))

    skf = GroupKFold(n_splits=6)
    
    print("Training XGBoost Models using GroupKFold...")
    for i, (idxT, idxV) in enumerate( skf.split(X_train, y_train, groups=X_train['DT_M']) ):
        month = X_train.iloc[idxV]['DT_M'].iloc[0]
        print(f'Fold {i} withholding month {month}')
        
        clf = xgb.XGBClassifier(
            n_estimators=500, # Reduced to 500 from 5000 to drastically improve local training time
            max_depth=12,
            learning_rate=0.02,
            subsample=0.8,
            colsample_bytree=0.4,
            missing=-1,
            eval_metric='auc',
            tree_method='gpu_hist' if USE_GPU else 'hist'
        )        
        
        h = clf.fit(X_train[cols].iloc[idxT], y_train.iloc[idxT], 
                eval_set=[(X_train[cols].iloc[idxV],y_train.iloc[idxV])],
                verbose=50, early_stopping_rounds=50)
    
        oof[idxV] += clf.predict_proba(X_train[cols].iloc[idxV])[:,1]
        preds += clf.predict_proba(X_test[cols])[:,1]/skf.n_splits

        model_path = os.path.join(MODEL_DIR, f'xgb_model_fold_{i}.pkl')
        with open(model_path, 'wb') as f:
            pickle.dump(clf, f)
        print(f"Saved fold {i} model to {model_path}")

        del h, clf
        gc.collect()

    auc = roc_auc_score(y_train,oof)
    print (f'XGB95 OOF CV= {auc}')
    
    try:
        sample_submission = pd.read_csv(SAMPLE_SUBMISSION_PATH)
        sample_submission.isFraud = preds
        sub_path = os.path.join(SUBMISSION_DIR, 'sub_xgb_95.csv')
        sample_submission.to_csv(sub_path, index=False)
        print(f"Saved submission to {sub_path}")
    except Exception as e:
        print("Could not save submission: sample submission file might be missing or formatting is incorrect.", e)

if __name__ == '__main__':
    train()
