import pandas as pd
from sklearn import preprocessing
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
import math
import joblib
from sklearn.model_selection import KFold, cross_val_score
from hyperopt import hp,fmin,tpe,Trials

def train1(params):
    a=params['a']
    b=params['b']
    c=params['c']
    d=params['d']
    N=params['N']
    k=a**2*Matern(length_scale=b,nu=c)
    gpr=GaussianProcessRegressor(kernel=k,alpha=d,n_restarts_optimizer=N,normalize_y=True)
    cv = KFold(n_splits=5, shuffle=True)
    return -cross_val_score(gpr,x_train_std,y_train,cv=cv,scoring = "neg_mean_squared_error").mean()


if __name__ == "__main__":
    train=pd.read_csv('Mordred_Tg_zhubu_train.csv')
    test=pd.read_csv('Mordred_Tg_zhubu_test.csv')
    x_train=train.iloc[:,:-1]
    y_train=train.iloc[:,[-1]]
    x_test=test.iloc[:,:-1]
    y_test=test.iloc[:,[-1]]

    mm_X = preprocessing.MinMaxScaler(feature_range=(-1, 1))  
    scaler_X = mm_X.fit(x_train)
    x_train_std=scaler_X.transform(x_train)
    x_test_std=scaler_X.transform(x_test)

    space={
        'a' : hp.uniform('a', 0,500),
        'b' : hp.uniform('b', 0,200),
        'c' : hp.choice('c', [1.5,2.5]),
        'd' : hp.uniform('d', 0.15,0.3),
        'N' : hp.randint('N', 20)
    }
    trials=Trials()
    best = fmin(train1, space=space, algo=tpe.suggest, max_evals=100,trials=trials)
    print(best)


    a=best['a']
    b=best['b']
    e=[1.5,2.5]
    c=e[best['c']]
    d=best['d']
    N=best['N']
    k=a**2*Matern(length_scale=b,nu=c)
    gpr=GaussianProcessRegressor(kernel=k,alpha=d,n_restarts_optimizer=N,normalize_y=True)
    gpr.fit(x_train_std, y_train)
    joblib.dump(gpr, "Tg gpr.pkl")

    y_train_pred,y_train_pred_std=gpr.predict(x_train_std,return_std=True)
    y_test_pred,y_test_pred_std=gpr.predict(x_test_std,return_std=True)

    print("Train")
    print("MAE:",mean_absolute_error(y_train,y_train_pred))
    print("RMSE:",math.sqrt(mean_squared_error(y_train,y_train_pred)))
    print("R2:",r2_score(y_train,y_train_pred))

    print("Test")
    print("MAE:",mean_absolute_error(y_test,y_test_pred))
    print("RMSE:",math.sqrt(mean_squared_error(y_test,y_test_pred)))
    print("R2:",r2_score(y_test,y_test_pred))

    y_train=pd.DataFrame(y_train)
    y_train.to_csv('y_train.csv')
    y_test=pd.DataFrame(y_test)
    y_test.to_csv('y_test.csv')

    y_train_pred=pd.DataFrame(y_train_pred,columns=['Tg'])
    y_train_pred_std=pd.DataFrame(y_train_pred_std,columns=['std'])
    train_pred=pd.DataFrame(data=pd.concat([y_train_pred,y_train_pred_std],axis=1))
    y_test_pred=pd.DataFrame(y_test_pred,columns=['Tg'])
    y_test_pred_std=pd.DataFrame(y_test_pred_std,columns=['std'])
    test_pred=pd.DataFrame(data=pd.concat([y_test_pred,y_test_pred_std],axis=1))
    train_pred.to_csv('y_train_pred.csv')
    test_pred.to_csv('y_test_pred.csv')