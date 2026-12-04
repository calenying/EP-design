import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score
from copy import deepcopy

def model(X,Y):
    model=LinearRegression()
    cv = KFold(n_splits=5, shuffle=True)
    return -cross_val_score(model,X,Y,cv=cv,scoring = "neg_mean_squared_error").mean()
    
def backward_select(data, target):
    ALL_score=[]
    variate = list(data.columns)
    
    score0=model(data,target)
    ALL_score.append((len(variate),score0))
    current_score,best_new_score = score0,score0
    best_candidate=deepcopy(variate)

    while variate:
        score_i = []
        for candidate in variate:
            variate_copy=deepcopy(variate)
            variate_copy.remove(candidate)
            X_new=data.loc[:,variate_copy]
            score=model(X_new,target)
            ALL_score.append((len(variate_copy),score))
            score_i.append((score,candidate)) 
            #print(score,candidate)
        score_i.sort(reverse = False)
        best_new_score = score_i[0][0]
        variate_copy=deepcopy(variate)
        variate_copy.remove(score_i[0][1])
        variate=deepcopy(variate_copy)
        print(best_new_score, variate)
        if current_score > best_new_score and len(variate)==10: 
            current_score=best_new_score
            best_candidate=deepcopy(variate)
        if len(variate)==10: #finish when feature number reach 10
            break

    print(best_candidate)
    X_selected=data.loc[:,best_candidate]
    return X_selected,best_new_score,ALL_score


if __name__ == "__main__":
    train=pd.read_csv("Mordred_epoxy_EP_chubu_train.csv")
    test=pd.read_csv("Mordred_epoxy_EP_chubu_test.csv")
    X_train=train.iloc[:,:-1]
    y_train=train.iloc[:,[-1]]
    X_selected,best_new_score,ALL_score = backward_select(X_train, y_train)
    train[X_selected.columns].to_csv('Mordred_EP_zhubu_train.csv',index=False)
    test[X_selected.columns].to_csv('Mordred_EP_zhubu_test.csv',index=False)