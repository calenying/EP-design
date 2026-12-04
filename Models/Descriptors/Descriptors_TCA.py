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
    train1=pd.read_csv("TCA/Mordred_LINE_EP_common_train.csv")
    x_train1=train1.iloc[:,1:-2]
    col_1=x_train1.columns

    train2=pd.read_csv("TCA/Mordred_epoxy_EP_common_train.csv")
    x_train2=train2.iloc[:,1:-2]
    col_2=x_train2.columns

    Xs_new, Xt_new, PA= TCA_fit(x_train1, x_train2, dim=5, kernel_type='rbf', gamma=0.5, lamb = 0.1) # close after fitting
    PA1=pd.DataFrame(PA)
    PA1.to_csv('TCA/TCA_EP.csv')

    #new data trans
    Xnew=pd.read_csv('Mordred_LINE_EP_common_val.csv')
    PA1=pd.read_csv('TCA/TCA_EP.csv')
    Xt_new=fit_new('rbf',x_train1, x_train2, Xnew, 0.5, PA1)
    Xt_new = pd.DataFrame(Xs_new.real)
    Xt_new.to_csv('TCA/P_LINE_EP_transformed_val.csv')