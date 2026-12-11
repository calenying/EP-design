import pandas as pd
import numpy as np
import scipy
import sklearn.metrics.pairwise

def TCA_fit(Xs, Xt, dim=5, kernel_type='rbf', gamma=0.001, lamb = 0.9):
    '''
    Transform Xs and Xt
    :param Xs: ns * n_feature, source feature
    :param Xt: nt * n_feature, target feature
    :return: Xs_new and Xt_new after TCA
    '''
    X = np.hstack((Xs.T, Xt.T))
    X /= np.linalg.norm(X, axis=0)
    m, n = X.shape
    ns, nt = len(Xs), len(Xt)
    e = np.vstack((1 / ns * np.ones((ns, 1)), -1 / nt * np.ones((nt, 1))))
    L = e * e.T
    L = L / np.linalg.norm(L, 'fro')
    H = np.eye(n) - 1 / n * np.ones((n, n))
    K = kernel(kernel_type, X.T, gamma)
    n_eye = m if kernel_type == 'primal' else n
    a = np.linalg.multi_dot([K, L, K.T]) + lamb * np.eye(n_eye)  #a=KLK+uI
    b = np.linalg.multi_dot([K, H, K.T]) #b=KHK
    w, V = scipy.linalg.eig(a, b)
    ind = np.argsort(w)
    A = V[:, ind[:dim]]
    PA = None 
    PA = A
    Z = np.dot(A.T, K)
    Z /= np.linalg.norm(Z, axis=0)
    Xs_new, Xt_new = Z[:, :ns].T, Z[:, ns:].T
    return Xs_new, Xt_new, PA

def kernel(Ktype,X,gamma):
    if Ktype=='rbf':
        K=sklearn.metrics.pairwise.rbf_kernel(X, Y=None, gamma=gamma)
    if Ktype=='linear':
        K=sklearn.metrics.pairwise.linear_kernel(X, Y=None)
    if Ktype=='poly':
        K=sklearn.metrics.pairwise.polynomial_kernel(X, Y=None, degree=3, gamma=gamma, coef0=1)
    if Ktype=='sigmoid':
        K=sklearn.metrics.pairwise.sigmoid_kernel(X, Y=None, gamma=gamma, coef0=1)
    if Ktype=='laplacian':
        K=sklearn.metrics.pairwise.laplacian_kernel(X, Y=None, gamma=gamma)
    return K


def fit_new(kernel_type,Xs,Xt,Xt2,gamma,PA):
    # Transform Xt2 as target and X as source
    X = np.hstack((Xs.T, Xt.T))
    X /= np.linalg.norm(X, axis=0)
    Xt2 = Xt2.T
    Xt2 /= np.linalg.norm(Xt2, axis=0)
    K = kernel_new(kernel_type, Xs2=X.T, Xt2 = Xt2.T, gamma=gamma)
    A = PA
    Xt2_new = np.dot(K,A).T
    Xt2_new/= np.linalg.norm(Xt2_new, axis=0)
    Xt2_new = Xt2_new.T
    return Xt2_new

def kernel_new(Ktype,Xs2, Xt2,gamma):
    if Ktype=='rbf':
        K=sklearn.metrics.pairwise.rbf_kernel(X=Xt2, Y=Xs2, gamma=gamma)
    if Ktype=='linear':
        K=sklearn.metrics.pairwise.linear_kernel(X=Xt2, Y=Xs2)
    if Ktype=='poly':
        K=sklearn.metrics.pairwise.polynomial_kernel(X=Xt2, Y=Xs2, degree=3, gamma=gamma, coef0=1)
    if Ktype=='sigmoid':
        K=sklearn.metrics.pairwise.sigmoid_kernel(X=Xt2, Y=Xs2, gamma=gamma, coef0=1)
    if Ktype=='laplacian':
        K=sklearn.metrics.pairwise.laplacian_kernel(X=Xt2, Y=Xs2, gamma=gamma)
    return K


if __name__ == "__main__":
    # common des
    train1=pd.read_csv("Mordred_line_chubu_train.csv")
    X1=train1.iloc[:,:-3]
    col_1=X1.columns
    Cond1=train1.iloc[:,-3:-1]
    train2_ep=pd.read_csv("Mordred_epoxy_EP_chubu_train.csv")
    X2_ep=train2_ep.iloc[:,:-3]
    col_2_ep=X2_ep.columns
    Cond2=train2_ep.iloc[:,-3:-1]
    train2_an=pd.read_csv("Mordred_epoxy_CURE_chubu_train.csv")
    X2_an=train2_an.iloc[:,:-3]
    col_2_an=X2_an.columns

    double_ep=[]
    for i in range(len(col_1)):
        for j in range(len(col_2_ep)):
            if col_1[i]==col_2_ep[j]:
                double_ep.append(col_2_ep[j])
    double_an=[]
    for i in range(len(col_1)):
        for j in range(len(col_2_an)):
            if col_1[i]==col_2_an[j]:
                double_an.append(col_2_an[j])

    train1_ep_common=train1[double_ep]
    train1_an_common=train1[double_an]
    train2_ep_common=train2_ep[double_ep]
    train2_an_common=train2_an[double_an]

    # TCA fit
    Xs_new_ep, Xt_new_ep, PA1= TCA_fit(train1_ep_common, train2_ep_common, dim=5, kernel_type='rbf', gamma=0.5, lamb = 0.1)
    PA1=pd.DataFrame(PA1)
    PA1.to_csv('TCA/TCA_EP.csv')
    Xs_new_an, Xt_new_an, PA2= TCA_fit(train1_an_common, train2_an_common, dim=5, kernel_type='rbf', gamma=0.5, lamb = 0.1)
    PA2=pd.DataFrame(PA2)
    PA2.to_csv('TCA/TCA_CURE.csv')
    Des_line_train=pd.concat((pd.DataFrame(Xs_new_ep.real),pd.DataFrame(Xs_new_an.real),Cond1),axis=1)
    Des_epoxy_train=pd.concat((pd.DataFrame(Xt_new_ep.real),pd.DataFrame(Xt_new_an.real),Cond2),axis=1)
    Des_line_train.to_csv('X1_transformed_train.csv')
    Des_epoxy_train.to_csv('X2_transformed_train.csv')

    #new data trans
    val1=pd.read_csv("Mordred_line_chubu_val.csv")
    Xt_new_ep=fit_new('rbf',train1_ep_common, train2_ep_common, val1[double_ep], 0.5, PA1)
    Xt_new_an=fit_new('rbf',train1_an_common, train2_an_common, val1[double_an], 0.5, PA2)
    Des_line_val=pd.concat((pd.DataFrame(Xt_new_ep.real),pd.DataFrame(Xt_new_an.real),val1.iloc[:,-3:-1]),axis=1)
    Des_line_val.to_csv('X1_transformed_val.csv')

    val2_ep=pd.read_csv("Mordred_epoxy_EP_chubu_val.csv")
    val2_an=pd.read_csv("Mordred_epoxy_CURE_chubu_val.csv")
    Xt_new_ep=fit_new('rbf',train1_ep_common, train2_ep_common, val2_ep[double_ep], 0.5, PA1)
    Xt_new_an=fit_new('rbf',train1_an_common, train2_an_common, val2_an[double_an], 0.5, PA2)
    Des_epoxy_val=pd.concat((pd.DataFrame(Xt_new_ep.real),pd.DataFrame(Xt_new_an.real),val2_ep.iloc[:,-3:-1]),axis=1)
    Des_epoxy_val.to_csv('X2_transformed_val.csv')

    test1=pd.read_csv("Mordred_line_chubu_test.csv")
    Xt_new_ep=fit_new('rbf',train1_ep_common, train2_ep_common, test1[double_ep], 0.5, PA1)
    Xt_new_an=fit_new('rbf',train1_an_common, train2_an_common, test1[double_an], 0.5, PA2)
    Des_line_test=pd.concat((pd.DataFrame(Xt_new_ep.real),pd.DataFrame(Xt_new_an.real),test1.iloc[:,-3:-1]),axis=1)
    Des_line_test.to_csv('X1_transformed_test.csv')

    test2_ep=pd.read_csv("Mordred_epoxy_EP_chubu_test.csv")
    test2_an=pd.read_csv("Mordred_epoxy_CURE_chubu_test.csv")
    Xt_new_ep=fit_new('rbf',train1_ep_common, train2_ep_common, test2_ep[double_ep], 0.5, PA1)
    Xt_new_an=fit_new('rbf',train1_an_common, train2_an_common, test2_an[double_an], 0.5, PA2)
    Des_epoxy_test=pd.concat((pd.DataFrame(Xt_new_ep.real),pd.DataFrame(Xt_new_an.real),test2_ep.iloc[:,-3:-1]),axis=1)
    Des_epoxy_test.to_csv('X2_transformed_test.csv')


