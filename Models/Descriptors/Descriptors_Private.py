import pandas as pd
import numpy as np
from rdkit import Chem
import mordred
from mordred import Calculator, descriptors
from scipy.stats import pearsonr
from sklearn.linear_model import Lasso,LinearRegression
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import train_test_split,KFold, cross_val_score
from copy import deepcopy
import math
import sympy
from sympy import *

def _largest_remainder(exact):
    counts = np.floor(exact).astype(int)
    r = int(round(exact.sum())) - counts.sum()
    if r > 0:
        order = np.argsort(-(exact - counts), kind="stable")
        for i in range(r):
            counts[order[i % len(counts)]] += 1
    return counts

def split_train_val_test(
    df: pd.DataFrame,
    strat_cols,
    ratios=(0.8, 0.1, 0.1),
    rare_threshold: int = 3):
    # divide dataset according to logF and Temp combination
    ratios = np.asarray(ratios, dtype=float)
    assert len(ratios) == 3 and np.isclose(ratios.sum(), 1.0)

    df = df.copy().reset_index(drop=True)
    N = len(df)
    key = df[strat_cols].astype(str).agg("||".join, axis=1)
    rng = np.random.default_rng()
    target = _largest_remainder(ratios * N)

    parts = [[], [], []]
    rare_pool = []
    for _, group_idx in df.groupby(key, sort=False).groups.items():
        pos = rng.permutation(np.asarray(group_idx))
        if len(pos) < rare_threshold:
            rare_pool.extend(pos)
        else:
            counts = _largest_remainder(ratios * len(pos))
            a, b, c = counts
            parts[0].extend(pos[:a])
            parts[1].extend(pos[a:a + b])
            parts[2].extend(pos[a + b:])
    if rare_pool:
        rare_pool = rng.permutation(np.asarray(rare_pool))
        deficit = target - np.array([len(p) for p in parts])
        for idx in rare_pool:
            i = int(np.argmax(deficit))
            parts[i].append(idx)
            deficit[i] -= 1

    return parts


def dimensionality_reduction_1(smiles):
    # Mordred descriptor calculation
    mols = []
    for i in smiles:
        mol = Chem.MolFromSmiles(i) 
        smile_1=Chem.MolToSmiles(mol)
        mol_1=Chem.MolFromSmiles(smile_1) 
        mols.append(mol_1)

    calc = Calculator(descriptors,ignore_3D=True)
    result = []
    result = calc.pandas(mols)
    #result.to_csv('/Result_ep.csv')

    # Delete descriptors with invalid values
    file_1=result
    for column_name,rows in file_1.iteritems():
        for row in rows:
            if type(row) == mordred.error.Missing:           
                file_1.drop([column_name],axis = 1,inplace = True)
                break
    columns_1 = file_1.columns.values
    print(len(columns_1))

    # Delete descriptors with missing values
    queshi=[]
    for i in range(len(columns_1)):
        if file_1.isnull().any()[i]==True:
            queshi.append(columns_1[i])
            print(i,columns_1[i],file_1.isnull().any()[i])
            
    file_2 = file_1.drop(queshi, axis = 1)
    columns_2 = file_2.columns.values
    print(len(columns_2))
    #file_2.to_csv('Mordred_epoxy_EP effective.csv')
    return file_2,columns_2


def dimensionality_reduction_2(x_train2,y_train2):
    # Delete low variance descriptors
    select = VarianceThreshold(threshold = 0.1)
    X_new = select.fit_transform(x_train2.values)
    columns_3=x_train2.columns

    file_3 = pd.DataFrame(X_new, columns = np.array(columns_3)[select.get_support()==True])
    columns_4 = file_3.columns.values
    print(len(columns_4))

    # Delete descriptors with a high proportion of duplicate values
    delect_2=[]
    for i in range(len(columns_4)):
        e=file_3.iloc[:,i]
        f = e.value_counts(normalize=True)
        if f.values[0]>0.9:
            print('Delete%s' % columns_4[i],f.values[0])
            delect_2.append(columns_4[i])
            
    file_4 = file_3.drop(delect_2, axis = 1)
    columns_5 = file_4.columns.values
    print(len(columns_5))

    # Delete descriptors with high correlation
    i=0
    while i<len(columns_5):
        c=0
        for j in range(i + 1, len(columns_5)):
            r = pearsonr(file_4.iloc[:, i],file_4.iloc[:, j])      
            if abs(r[0])>0.9:
                c=1
                a=pearsonr(file_4.iloc[:, i],y_train2.values.ravel())
                b=pearsonr(file_4.iloc[:, j],y_train2.values.ravel())
                if abs(a[0])>abs(b[0]):
                    file_4 = file_4.drop(columns_5[j], axis=1)
                    print("Delete%s" % columns_5[j])
                    columns_5=np.delete(columns_5,j)        
                else:
                    file_4 = file_4.drop(columns_5[i], axis=1)
                    print("Delete%s" % columns_5[i])
                    columns_5=np.delete(columns_5,i)
                i=0
                break
        if j==len(columns_5)-1 and c==0:
            i=i+1
            
    # Descriptors after preliminary dimensionality reduction
    remain_columns = file_4.columns.values.tolist()
    print(len(remain_columns))
    print(remain_columns)
    return remain_columns

def Ve_calc(N_ep,M_ep,N_an,M_an,Nratio):
    r = 1
    p = 0.9
    g = int(N_ep)
    f = int(N_an)
    Pm_all = 0

    x,y = symbols('x,y',real = True)
    Pi = sympy.solve(r*p**2*x**(g-1)-x-r*p**2+1,x)
    for num in Pi:
        if num > 0 and num < 1:
            solve1 = num
    x,y = symbols('x,y',real = True)
    Pi = sympy.solve(r*p**2*x**(f-1)-x-r*p**2+1,x)
    for num in Pi:
        if num > 0 and num < 1:
            solve2 = num

    if g>2:
        for m in range(3,g+1):
            factorial_g = math.factorial(g)
            factorial_m = math.factorial(m)
            factorial_g_m = math.factorial(g-m)
            Pm = sympy.solve((factorial_g/(factorial_m*factorial_g_m))*solve1**(g-m)*(1-solve1)**m-y,y)
            Pm = float(Pm[0])
            Pm_all += m*Pm
    if f>2:
        for m in range(3,f+1):
            factorial_f = math.factorial(f)
            factorial_m = math.factorial(m)
            factorial_f_m = math.factorial(f-m)
            Pm = sympy.solve((factorial_f/(factorial_m*factorial_f_m))*solve2**(f-m)*(1-solve2)**m-y,y)
            Pm = float(Pm[0])
            Pm_all += m*Pm
    EC = Pm_all/2
    mass = Nratio*M_ep+(1-Nratio)*M_an
    Vep1000 = EC/mass*1000
    return Vep1000

def LASSO(train):
    x_train=train.iloc[:,:-1]
    y_train=train.iloc[:,[-1]]

    for a in range(1,100):
        print(a/100)
        model_lasso = Lasso(alpha =a/100).fit(x_train,y_train)
        coefs = pd.DataFrame({'coefficient':model_lasso.coef_}, index = x_train.columns)
        coef = coefs[coefs['coefficient'] != 0]
        print(model_lasso.score(x_train,y_train))
        print("Lasso picked "+str(sum(model_lasso.coef_ != 0))
        +" variables and eliminated the other "
        +str(sum(model_lasso.coef_ == 0))+" variables.")
        if sum(model_lasso.coef_ != 0)==12 and "logF" in coef.index and "Temp" in coef.index:
            a1=a/100
            break

    model_lasso = Lasso(alpha = a1).fit(x_train,y_train)
    coefs = pd.DataFrame({'coefficient':model_lasso.coef_}, index = x_train.columns)
    coef = coefs[coefs['coefficient'] != 0]
    print("Lasso picked "+str(sum(model_lasso.coef_ != 0))
    +" variables and eliminated the other "
    +str(sum(model_lasso.coef_ == 0))+" variables.")
    X_final_train = train[coef.index]
    print(X_final_train.columns)

    return X_final_train.columns[:10]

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
        score_i.sort(reverse = False)
        best_new_score = score_i[0][0]
        variate_copy=deepcopy(variate)
        variate_copy.remove(score_i[0][1])
        variate=deepcopy(variate_copy)
        print(best_new_score, variate)
        if current_score > best_new_score and len(variate)==10: 
            current_score=best_new_score
            best_candidate=deepcopy(variate)
        if len(variate)==10:
            break
    print(best_candidate)
    X_selected=data.loc[:,best_candidate]
    return best_candidate


if __name__ == "__main__":
    file = pd.read_csv("Data/epoxy.csv")
    smiles_ep = file['epoxy']
    smiles_an = file['cure']

    file_2_ep,columns_2_ep=dimensionality_reduction_1(smiles_ep)
    file_2_an,columns_2_an=dimensionality_reduction_1(smiles_an)

    split_idx = split_train_val_test(file, strat_cols=["logF", "Temp"], ratios=(0.8, 0.1, 0.1))
    x_train2_ep=file_2_ep.iloc[split_idx[0],:]
    x_train2_an=file_2_an.iloc[split_idx[0],:]
    y_train2=file.loc[:,['P']].iloc[split_idx[0],:]
    
    remain_ep_col=dimensionality_reduction_2(x_train2_ep,y_train2)
    remain_an_col=dimensionality_reduction_2(x_train2_an,y_train2)

    file_3_ep = pd.DataFrame(data = file_2_ep, columns = remain_ep_col)
    file_3_ep.insert(len(remain_ep_col),"logF",file.loc[:,['logF']])
    file_3_ep.insert(len(remain_ep_col)+1,"Temp",file.loc[:,['Temp']])
    file_3_ep.insert(len(remain_ep_col)+2,"P",file.loc[:,['P']])
    file_3_ep.iloc[split_idx[0],:].to_csv('Mordred_epoxy_EP_chubu_train.csv',index=False)
    file_3_ep.iloc[split_idx[1],:].to_csv('Mordred_epoxy_EP_chubu_val.csv',index=False)
    file_3_ep.iloc[split_idx[2],:].to_csv('Mordred_epoxy_EP_chubu_test.csv',index=False)

    file_3_an = pd.DataFrame(data = file_2_an, columns = remain_an_col)
    file_3_an.insert(len(remain_an_col),"logF",file.loc[:,['logF']])
    file_3_an.insert(len(remain_an_col)+1,"Temp",file.loc[:,['Temp']])
    file_3_an.insert(len(remain_an_col)+2,"P",file.loc[:,['P']])
    file_3_an.iloc[split_idx[0],:].to_csv('Mordred_epoxy_CURE_chubu_train.csv',index=False)
    file_3_an.iloc[split_idx[1],:].to_csv('Mordred_epoxy_CURE_chubu_val.csv',index=False)
    file_3_an.iloc[split_idx[2],:].to_csv('Mordred_epoxy_CURE_chubu_test.csv',index=False)

    Mep=file["M1"]
    NO=file["fep"]
    Man=file["M2"]
    NC=file["fam"]
    Nratio=file["Nratio"]
    Wratio=file["Wratio"]
    Ve=[]
    W_ratio=[]
    for i in range(len(file)):
        Ve.append(Ve_calc(NO[i],Mep[i],NC[i],Man[i],Nratio[i]))
    Ve=pd.DataFrame(Ve)
    x_new=pd.concat((Nratio,Wratio,Ve,NO,NC),axis=1)

    train_ep=pd.read_csv('Mordred_epoxy_EP_chubu_train.csv')
    val_ep=pd.read_csv('Mordred_epoxy_EP_chubu_val.csv')
    test_ep=pd.read_csv('Mordred_epoxy_EP_chubu_test.csv')
    cols_lasso_ep=LASSO(train_ep)
    train_an=pd.read_csv('Mordred_epoxy_CURE_chubu_train.csv')
    val_an=pd.read_csv('Mordred_epoxy_CURE_chubu_val.csv')
    test_an=pd.read_csv('Mordred_epoxy_CURE_chubu_test.csv')
    cols_lasso_an=LASSO(train_an)

    Des_train=pd.concat((train_ep[cols_lasso_ep],train_an[cols_lasso_an],x_new.iloc[split_idx[0],:]),axis=1)
    Des_val=pd.concat((val_ep[cols_lasso_ep],val_an[cols_lasso_an],x_new.iloc[split_idx[1],:]),axis=1)
    Des_test=pd.concat((test_ep[cols_lasso_ep],test_an[cols_lasso_an],x_new.iloc[split_idx[2],:]),axis=1)
    Des_train.to_csv('Mordred_epoxy_train.csv')
    Des_val.to_csv('Mordred_epoxy_val.csv')
    Des_test.to_csv('Mordred_epoxy_test.csv')
    
    
    '''# Tg
    train, test = train_test_split(file, test_size = 0.2)
    split_idx=[train.index,test.index]
    train_ep=pd.read_csv("Mordred_epoxy_EP_chubu_train.csv")
    test_ep=pd.read_csv("Mordred_epoxy_EP_chubu_test.csv")
    train_an=pd.read_csv("Mordred_epoxy_CURE_chubu_train.csv")
    test_an=pd.read_csv("Mordred_epoxy_CURE_chubu_test.csv")
    x_train_ep=train_ep.iloc[:,:-1]
    y_train_ep=train_ep.iloc[:,[-1]]
    x_train_an=train_an.iloc[:,:-1]
    y_train_an=train_an.iloc[:,[-1]]
    best_candidate_ep = backward_select(x_train_ep,y_train_ep)
    best_candidate_an = backward_select(x_train_an,y_train_an)
    Des_train=pd.concat((train_ep[best_candidate_ep],train_an[best_candidate_an],x_new.iloc[split_idx[0],:]),axis=1)
    Des_test=pd.concat((test_ep[best_candidate_ep],test_an[best_candidate_an],x_new.iloc[split_idx[1],:]),axis=1)
    Des_train.to_csv('Mordred_epoxy_train.csv')
    Des_test.to_csv('Mordred_epoxy_test.csv')'''