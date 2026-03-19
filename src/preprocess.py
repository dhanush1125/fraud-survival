import numpy as np
import pandas as pd
import gc
from .config import *

# Define columns and types
str_type = ['ProductCD', 'card4', 'card6', 'P_emaildomain', 'R_emaildomain','M1', 'M2', 'M3', 'M4','M5',
            'M6', 'M7', 'M8', 'M9', 'id_12', 'id_15', 'id_16', 'id_23', 'id_27', 'id_28', 'id_29', 'id_30', 
            'id_31', 'id_33', 'id_34', 'id_35', 'id_36', 'id_37', 'id_38', 'DeviceType', 'DeviceInfo']
str_type += ['id-12', 'id-15', 'id-16', 'id-23', 'id-27', 'id-28', 'id-29', 'id-30', 
            'id-31', 'id-33', 'id-34', 'id-35', 'id-36', 'id-37', 'id-38']

cols = ['TransactionID', 'TransactionDT', 'TransactionAmt',
       'ProductCD', 'card1', 'card2', 'card3', 'card4', 'card5', 'card6',
       'addr1', 'addr2', 'dist1', 'dist2', 'P_emaildomain', 'R_emaildomain',
       'C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'C8', 'C9', 'C10', 'C11',
       'C12', 'C13', 'C14', 'D1', 'D2', 'D3', 'D4', 'D5', 'D6', 'D7', 'D8',
       'D9', 'D10', 'D11', 'D12', 'D13', 'D14', 'D15', 'M1', 'M2', 'M3', 'M4',
       'M5', 'M6', 'M7', 'M8', 'M9']

v =  [1, 3, 4, 6, 8, 11, 13, 14, 17, 20, 23, 26, 27, 30, 36, 37, 40, 41, 44, 47, 48]
v += [54, 56, 59, 62, 65, 67, 68, 70, 76, 78, 80, 82, 86, 88, 89, 91]
v += [107, 108, 111, 115, 117, 120, 121, 123, 124, 127, 129, 130, 136]
v += [138, 139, 142, 147, 156, 162, 165, 160, 166, 178, 176, 173, 182]
v += [187, 203, 205, 207, 215, 169, 171, 175, 180, 185, 188, 198, 210, 209]
v += [218, 223, 224, 226, 228, 229, 235, 240, 258, 257, 253, 252, 260, 261]
v += [264, 266, 267, 274, 277, 220, 221, 234, 238, 250, 271]
v += [294, 284, 285, 286, 291, 297, 303, 305, 307, 309, 310, 320, 281, 283, 289, 296, 301, 314]

cols += ['V'+str(x) for x in v]
dtypes = {}
for c in cols+['id_0'+str(x) for x in range(1,10)]+['id_'+str(x) for x in range(10,34)]+\
    ['id-0'+str(x) for x in range(1,10)]+['id-'+str(x) for x in range(10,34)]:
        dtypes[c] = 'float32'
for c in str_type: dtypes[c] = 'category'

def encode_FE(df1, df2, cols):
    for col in cols:
        df = pd.concat([df1[col],df2[col]])
        vc = df.value_counts(dropna=True, normalize=True).to_dict()
        vc[-1] = -1
        nm = col+'_FE'
        df1[nm] = df1[col].map(vc).astype('float32')
        df2[nm] = df2[col].map(vc).astype('float32')

def encode_LE(col,train,test):
    df_comb = pd.concat([train[col],test[col]],axis=0)
    df_comb,_ = pd.factorize(df_comb, sort=True)
    nm = col
    if df_comb.max()>32000: 
        train[nm] = df_comb[:len(train)].astype('int32')
        test[nm] = df_comb[len(train):].astype('int32')
    else:
        train[nm] = df_comb[:len(train)].astype('int16')
        test[nm] = df_comb[len(train):].astype('int16')
    del df_comb; gc.collect()

def encode_AG(main_columns, uids, aggregations=['mean'], train_df=None, test_df=None, fillna=True, usena=False):
    for main_column in main_columns:  
        for col in uids:
            for agg_type in aggregations:
                new_col_name = main_column+'_'+col+'_'+agg_type
                temp_df = pd.concat([train_df[[col, main_column]], test_df[[col,main_column]]])
                if usena: temp_df.loc[temp_df[main_column]==-1,main_column] = np.nan
                temp_df = temp_df.groupby([col])[main_column].agg([agg_type]).reset_index().rename(
                                                        columns={agg_type: new_col_name})
                temp_df.index = list(temp_df[col])
                temp_df = temp_df[new_col_name].to_dict()   
                train_df[new_col_name] = train_df[col].map(temp_df).astype('float32')
                test_df[new_col_name]  = test_df[col].map(temp_df).astype('float32')
                if fillna:
                    train_df[new_col_name].fillna(-1,inplace=True)
                    test_df[new_col_name].fillna(-1,inplace=True)

def encode_CB(col1,col2,df1=None,df2=None):
    nm = col1+'_'+col2
    df1[nm] = df1[col1].astype(str)+'_'+df1[col2].astype(str)
    df2[nm] = df2[col1].astype(str)+'_'+df2[col2].astype(str) 
    encode_LE(nm,train=df1,test=df2)

def encode_AG2(main_columns, uids, train_df=None, test_df=None):
    for main_column in main_columns:  
        for col in uids:
            comb = pd.concat([train_df[[col]+[main_column]],test_df[[col]+[main_column]]],axis=0)
            mp = comb.groupby(col)[main_column].agg(['nunique'])['nunique'].to_dict()
            train_df[col+'_'+main_column+'_ct'] = train_df[col].map(mp).astype('float32')
            test_df[col+'_'+main_column+'_ct'] = test_df[col].map(mp).astype('float32')

def load_and_preprocess():
    print("Loading data...")
    X_train = pd.read_csv(TRAIN_TRANSACTION_PATH, index_col='TransactionID', dtype=dtypes, usecols=cols+['isFraud'])
    train_id = pd.read_csv(TRAIN_IDENTITY_PATH, index_col='TransactionID', dtype=dtypes)
    X_train = X_train.merge(train_id, how='left', left_index=True, right_index=True)
    
    X_test = pd.read_csv(TEST_TRANSACTION_PATH, index_col='TransactionID', dtype=dtypes, usecols=cols)
    test_id = pd.read_csv(TEST_IDENTITY_PATH, index_col='TransactionID', dtype=dtypes)
    fix = {o:n for o, n in zip(test_id.columns, train_id.columns)}
    test_id.rename(columns=fix, inplace=True)
    X_test = X_test.merge(test_id, how='left', left_index=True, right_index=True)
    
    y_train = X_train['isFraud'].copy()
    del train_id, test_id; del X_train['isFraud']; gc.collect()

    print("Normalizing D columns...")
    for i in range(1,16):
        if i in [1,2,3,5,9]: continue
        X_train['D'+str(i)] =  X_train['D'+str(i)] - X_train.TransactionDT/np.float32(24*60*60)
        X_test['D'+str(i)] = X_test['D'+str(i)] - X_test.TransactionDT/np.float32(24*60*60) 

    print("Label encoding categorical variables...")
    for f in X_train.columns:
        if (str(X_train[f].dtype)=='category')|(X_train[f].dtype=='object'): 
            df_comb = pd.concat([X_train[f],X_test[f]],axis=0)
            df_comb,_ = pd.factorize(df_comb, sort=True)
            if df_comb.max()>32000: 
                X_train[f] = df_comb[:len(X_train)].astype('int32')
                X_test[f] = df_comb[len(X_train):].astype('int32')
            else:
                X_train[f] = df_comb[:len(X_train)].astype('int16')
                X_test[f] = df_comb[len(X_train):].astype('int16')
        elif f not in ['TransactionAmt','TransactionDT']:
            mn = np.min((X_train[f].min(),X_test[f].min()))
            X_train[f] -= np.float32(mn)
            X_test[f] -= np.float32(mn)
            X_train[f].fillna(-1,inplace=True)
            X_test[f].fillna(-1,inplace=True)

    print("Processing cents feature...")
    X_train['cents'] = (X_train['TransactionAmt'] - np.floor(X_train['TransactionAmt'])).astype('float32')
    X_test['cents'] = (X_test['TransactionAmt'] - np.floor(X_test['TransactionAmt'])).astype('float32')
    
    print("Frequency Encoding...")
    encode_FE(X_train,X_test,['addr1','card1','card2','card3','P_emaildomain'])
    encode_CB('card1','addr1', X_train, X_test)
    encode_CB('card1_addr1','P_emaildomain', X_train, X_test)
    encode_FE(X_train,X_test,['card1_addr1','card1_addr1_P_emaildomain'])
    
    print("Group Aggregate...")
    encode_AG(['TransactionAmt','D9','D11'],['card1','card1_addr1','card1_addr1_P_emaildomain'],['mean','std'], train_df=X_train, test_df=X_test, usena=True)
    
    return X_train, X_test, y_train
