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


def _P(f_self, f_other):
    if f_self < 3:
        return None
    p = 0.9
    x = symbols('x', real=True)
    expr = x - (1 - p) - p*((1 - p) + p*x**(f_self - 1))**(f_other - 1)
    coeffs = [float(c) for c in sympy.Poly(sympy.expand(expr), x).all_coeffs()]
    roots = np.roots(coeffs)
    cand = [r.real for r in roots
            if abs(r.imag) < 1e-8 and 1e-10 < r.real < 1 - 1e-10]
    return min(cand)

def _ends(f, P):
    return sum(m * factorial(f)//(factorial(m)*factorial(f-m))
               * P**(f-m) * (1-P)**m for m in range(3, f+1))

def Ve_calc(N_ep,M_ep,N_an,M_an):
    epoxy_functional_groups = N_ep
    amine_functional_groups = N_an/2

    r = 1 
    p = 0.9 
    
    g = int(epoxy_functional_groups) 
    f = int(2*amine_functional_groups)
    Pm_all = 0

    solve1 = _P(g, f)
    solve2 = _P(f, g) 

    if g>2:
        Pm_all += f * _ends(g, solve1) 
    if f>2:
        Pm_all += g * _ends(f, solve2) 
    EC = Pm_all/2

    mass = f*M_ep+g*M_an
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
