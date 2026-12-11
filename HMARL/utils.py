import numpy as np
import pandas as pd
import math
import sympy
from sympy import *
import sklearn.metrics.pairwise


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
