import numpy as np
import pandas as pd
import tensorflow as tf
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors
from mordred import Calculator, descriptors
import math
import sympy
from sympy import *
from sklearn.model_selection import train_test_split
from sklearn import preprocessing
import joblib
import pickle
import gzip
from utils import split_train_val_test, Ve_calc, fit_new

class Benchmark(object):
    def __init__(self,num_1,smiles_1,num_2,smiles_2):
        self.num_1 = num_1
        self.num_2 = num_2
        self.smiles_1 = smiles_1
        self.smiles_2 = smiles_2
        self.Tg=None
        self.P=None
        self.tanD = None
        self.SAscore_1 = None
        self.SAscore_2 = None
        self.Score = None
        self.input_calc()
        self.score()

    def score(self):
        self.Tg = np.around(self.pred_Tg(), 1)
        self.P = np.around(self.pred_P(), 2)
        self.tanD = np.around(self.pred_tanD(), 4)
        SAscore_12=self.pred_SA()
        self.SAscore_1 = [np.round(SAscore_12[0][0], 2)]
        self.SAscore_2 = [np.round(SAscore_12[0][1], 2)]
        
        score=[]
        for i in range(len(self.smiles_1)):
            for j in range(len(self.smiles_2)):
                Tg_score = self.score_Tg(self.Tg[i*len(self.smiles_2)+j])
                P_score = self.score_P(self.P[i*len(self.smiles_2)+j])
                tanD_score = self.score_D(self.tanD[i*len(self.smiles_2)+j])
                SA_score_1 = self.score_SA(self.SAscore_1[i*len(self.smiles_2)+j])
                SA_score_2 = self.score_SA(self.SAscore_2[i*len(self.smiles_2)+j])
                SA_score = (SA_score_1 + SA_score_2) / 2
                score.append(np.around(((Tg_score + P_score + tanD_score + SA_score) / 4), 4))
        self.Score=score

    def input_calc(self):
        calc = Calculator(descriptors,ignore_3D=True)

        mols_1 = []
        for i in self.smiles_1:
            mol = Chem.MolFromSmiles(i)
            mols_1.append(mol)
        self.des_1 = []
        self.des_1 = calc.pandas(mols_1)

        mols_2 = []
        for i in self.smiles_2:
            mol = Chem.MolFromSmiles(i)
            mols_2.append(mol)
        self.des_2 = []
        self.des_2 = calc.pandas(mols_2)

        M_1=self.des_1['MW'].values
        M_2=self.des_2['MW'].values
        self.NO=self.des_1['n3HRing'].values
        self.NC=(2*self.des_2['NsNH2']+self.des_2['NssNH']+self.des_2['NdNH']+self.des_2['NaaNH']).values
        
        self.Nratio=[]
        self.Wratio=[]
        self.Ve=[]
        for i in range(len(self.smiles_1)):
            for j in range(len(self.smiles_2)):
                Nratio_0=self.NC[j]/(self.NO[i]+self.NC[j])
                self.Nratio.append(Nratio_0)
                Wratio_0=(self.NC[j]*M_1[i])/(self.NO[i]*M_2[j]+self.NC[j]*M_1[i])
                self.Wratio.append(Wratio_0)
                self.Ve.append(Ve_calc(self.NO[i],M_1[i],self.NC[j],M_2[j],Nratio_0,Wratio_0))

        
    def pred_Tg(self):
        train=pd.read_csv('Models/Tg/Mordred_Tg_train.csv')
        x_train=train.iloc[:,:-1]
        mm_X = preprocessing.MinMaxScaler(feature_range=(-1, 1))  
        scaler_X = mm_X.fit(x_train)

        desname_1=train.columns[:10]
        desname_2=train.columns[10:20]
        des_calc_1=self.des_1[desname_1]
        des_calc_2=self.des_2[desname_2]
        
        x_new=[]
        for i in range(len(self.smiles_1)):
            for j in range(len(self.smiles_2)):
                x_new_0=np.hstack((des_calc_1.iloc[i:i+1,:].values[0],des_calc_2.iloc[j:j+1,:].values[0]))
                B=np.concatenate((x_new_0,[self.Nratio[i],self.Wratio[j],self.Ve[i*len(self.smiles_2)+j],self.NO[i],self.NC[j]]))
                x_new.append(B)
        x_new=pd.DataFrame(data=x_new,columns=train.columns[:-1])
        x_new_std=scaler_X.transform(x_new)
        Tg_GPR = joblib.load("/home/yh233/RL/Pred_models_12/Tg_model/Tg gpr.pkl")
        Tg_pred,Tg_pred_std=Tg_GPR.predict(x_new_std,return_std=True)
        return Tg_pred
        
        
    def pred_P(self):        
        train2=pd.read_csv('Models/Permittivity/Mordred_epoxy_P_train.csv')
        x_train2=train2.iloc[:,1:-3]
        mm_X_private = preprocessing.MinMaxScaler(feature_range=(-1, 1))  
        scaler_X_private = mm_X_private.fit(x_train2)

        desname_1=train2.columns[:10]
        desname_2=train2.columns[10:20]
        desname_2 = [s[:-2] if s.endswith('.1') else s for s in desname_2]
        des_calc_1=self.des_1[desname_1]
        des_calc_2=self.des_2[desname_2]

        x_private=[]
        for i in range(len(self.smiles_1)):
            for j in range(len(self.smiles_2)):
                x_new_0=np.hstack((des_calc_1.iloc[i:i+1,:].values[0],des_calc_2.iloc[j:j+1,:].values[0]))
                B=np.concatenate((x_new_0,[self.Nratio[i],self.Wratio[j],self.Ve[i*len(self.smiles_2)+j],self.NO[i],self.NC[j]]))
                x_private.append(B)
        x_private=pd.DataFrame(data=x_private,columns=train2.columns[1:-3])
        x_private_std=scaler_X_private.transform(x_private)

        #Linear
        train31 = pd.read_csv('Models/Permittivity/X1_transformed_train.csv')
        x_train31=train31.iloc[:,1:-1]
        mm_X_shared = preprocessing.MinMaxScaler(feature_range=(-1, 1))  
        scaler_X_shared = mm_X_shared.fit(x_train31)

        #EP
        train1_EP=pd.read_csv("Models/Permittivity/TCA/Mordred_LINE_EP_common_train.csv")
        x_train1_EP=train1_EP.iloc[:,1:-2]
        train2_EP=pd.read_csv("Models/Permittivity/TCA/Mordred_epoxy_EP_common_train.csv")
        x_train2_EP=train2_EP.iloc[:,1:-2]
        PA_EP=pd.read_csv('Models/Permittivity/TCA/TCA_EP.csv').iloc[:,1:]

        Columns_EP=x_train1_EP.columns
        test_EP=self.des_1[Columns_EP]
        Xt_new_EP=fit_new('rbf', x_train1_EP, x_train2_EP, test_EP, 0.5, PA_EP)
        Xt_new_EP = pd.DataFrame(Xt_new_EP.real)
        
        #AN
        train1_AN=pd.read_csv("Models/Permittivity/TCA/Mordred_LINE_CURE_common_train.csv")
        x_train1_AN=train1_AN.iloc[:,1:-2]
        train2_AN=pd.read_csv("Models/Permittivity/TCA/Mordred_epoxy_CURE_common_train.csv")
        x_train2_AN=train2_AN.iloc[:,1:-2]
        PA_AN=pd.read_csv('Models/Permittivity/TCA/TCA_CURE.csv').iloc[:,1:]

        Columns_AN=x_train1_AN.columns
        test_AN=self.des_2[Columns_AN]
        Xt_new_AN=fit_new('rbf', x_train1_AN, x_train2_AN, test_AN, 0.5, PA_AN)
        Xt_new_AN = pd.DataFrame(Xt_new_AN.real)


        x_shared=[]
        for i in range(len(self.smiles_1)):
            for j in range(len(self.smiles_2)):
                x_test_0=np.hstack((Xt_new_EP.iloc[i:i+1,:].values[0],Xt_new_AN.iloc[j:j+1,:].values[0]))
                logF=6
                Temp=25
                B=np.concatenate((x_test_0,[logF,Temp]))
                x_shared.append(B)
        x_shared=pd.DataFrame(data=x_shared,columns=['0', '1', '2', '3', '4', '0.1', '1.1', '2.1', '3.1', '4.1', 'logF', 'T'])
        x_shared_std=scaler_X_shared.transform(x_shared)
        
        tf.reset_default_graph()
        saver_1 = tf.train.import_meta_graph('Models/Permittivity/A3/ANN.meta')
        graph_1 = tf.get_default_graph()

        X_P2 = graph_1.get_tensor_by_name('X2:0')
        X_P3 = graph_1.get_tensor_by_name('X3:0')
        keep_probP2 = graph_1.get_tensor_by_name('KP2:0')
        keep_probP3 = graph_1.get_tensor_by_name('KP3:0')
        keep_probP5 = graph_1.get_tensor_by_name('KP5:0')
        pred_P = graph_1.get_tensor_by_name('add_4:0')
        is_train_P = graph_1.get_tensor_by_name('is_train:0')
        
        with tf.Session() as sess:
            saver_1.restore(sess,'Models/Permittivity/A3/ANN')
            P_pred = np.array(sess.run(pred_P,feed_dict={X_P2:x_private_std,X_P3:x_shared_std,keep_probP2:1,keep_probP3:1, keep_probP5:1,is_train_P:False}))
        tf.reset_default_graph()
        return P_pred


    def pred_tanD(self):
        train2=pd.read_csv('Models/Loss/Mordred_epoxy_D_train.csv')
        x_train2=train2.iloc[:,1:-3]
        mm_X_private = preprocessing.MinMaxScaler(feature_range=(-1, 1))  
        scaler_X_private = mm_X_private.fit(x_train2)

        desname_1=train2.columns[:10]
        desname_2=train2.columns[10:20]
        desname_2 = [s[:-2] if s.endswith('.1') else s for s in desname_2]
        des_calc_1=self.des_1[desname_1]
        des_calc_2=self.des_2[desname_2]

        x_private=[]
        for i in range(len(self.smiles_1)):
            for j in range(len(self.smiles_2)):
                x_new_0=np.hstack((des_calc_1.iloc[i:i+1,:].values[0],des_calc_2.iloc[j:j+1,:].values[0]))
                B=np.concatenate((x_new_0,[self.Nratio[i],self.Wratio[j],self.Ve[i*len(self.smiles_2)+j],self.NO[i],self.NC[j]]))
                x_private.append(B)
        x_private=pd.DataFrame(data=x_private,columns=train2.columns[1:-3])
        x_private_std=scaler_X_private.transform(x_private)

        #Linear
        train31 = pd.read_csv('Models/Loss/X1_transformed_train.csv')
        x_train31=train31.iloc[:,1:-1]
        mm_X_shared = preprocessing.MinMaxScaler(feature_range=(-1, 1))  
        scaler_X_shared = mm_X_shared.fit(x_train31)

        #EP
        train1_EP=pd.read_csv("Models/Loss/TCA/Mordred_LINE_EP_common_train.csv")
        x_train1_EP=train1_EP.iloc[:,1:-2]
        train2_EP=pd.read_csv("Models/Loss/TCA/Mordred_epoxy_EP_common_train.csv")
        x_train2_EP=train2_EP.iloc[:,1:-2]
        PA_EP=pd.read_csv('Models/Loss/TCA/TCA_EP.csv').iloc[:,1:]

        Columns_EP=x_train1_EP.columns
        test_EP=self.des_1[Columns_EP]
        Xt_new_EP=fit_new('rbf', x_train1_EP, x_train2_EP, test_EP, 0.5, PA_EP)
        Xt_new_EP = pd.DataFrame(Xt_new_EP.real)
        
        #AN
        train1_AN=pd.read_csv("Models/Loss/TCA/Mordred_LINE_CURE_common_train.csv")
        x_train1_AN=train1_AN.iloc[:,1:-2]
        train2_AN=pd.read_csv("Models/Loss/TCA/Mordred_epoxy_CURE_common_train.csv")
        x_train2_AN=train2_AN.iloc[:,1:-2]
        PA_AN=pd.read_csv('Models/Loss/TCA/TCA_CURE.csv').iloc[:,1:]

        Columns_AN=x_train1_AN.columns
        test_AN=self.des_2[Columns_AN]
        Xt_new_AN=fit_new('rbf', x_train1_AN, x_train2_AN, test_AN, 0.5, PA_AN)
        Xt_new_AN = pd.DataFrame(Xt_new_AN.real)

        x_shared=[]
        for i in range(len(self.smiles_1)):
            for j in range(len(self.smiles_2)):
                x_test_0=np.hstack((Xt_new_EP.iloc[i:i+1,:].values[0],Xt_new_AN.iloc[j:j+1,:].values[0]))
                logF=6
                Temp=25
                B=np.concatenate((x_test_0,[logF,Temp]))
                x_shared.append(B)
        x_shared=pd.DataFrame(data=x_shared,columns=['0', '1', '2', '3', '4', '0.1', '1.1', '2.1', '3.1', '4.1', 'logF', 'Temp'])
        x_shared_std=scaler_X_shared.transform(x_shared)
        
        tf.reset_default_graph()
        saver_2 = tf.train.import_meta_graph('Models/Loss/A3/ANN.meta')
        graph_2 = tf.get_default_graph()

        X_D2 = graph_2.get_tensor_by_name('X2:0')
        X_D3 = graph_2.get_tensor_by_name('X3:0')
        keep_probD2 = graph_2.get_tensor_by_name('KP2:0')
        keep_probD3 = graph_2.get_tensor_by_name('KP3:0')
        keep_probD5 = graph_2.get_tensor_by_name('KP5:0')
        pred_D = graph_2.get_tensor_by_name('add_6:0')
        is_train_D = graph_2.get_tensor_by_name('is_train:0')
        
        with tf.Session() as sess:
            saver_2.restore(sess,'Models/Loss/A3/ANN')
            tanD_pred = 2**np.array(sess.run(pred_D,feed_dict={X_D2:x_private_std,X_D3:x_shared_std,keep_probD2:1,keep_probD3:1, keep_probD5:1,is_train_D:False}))
        tf.reset_default_graph()
        return tanD_pred

    def pred_SA(self):
        FpScoresPath='Fpscores.pkl.gz'
        FpScoresData = pickle.load(gzip.open(FpScoresPath))
        FpScores = {}
        for i in FpScoresData:
            for j in range(1, len(i)):
                FpScores[i[j]] = float(i[0])

        sa_score = []
        for i in range(len(self.smiles_1)):
            for j in range(len(self.smiles_2)):
                mol_1 = Chem.MolFromSmiles(self.smiles_1[i])
                sa_score_1 = self.calculateSAScore(mol_1, FpScores)
                mol_2 = Chem.MolFromSmiles(self.smiles_2[j])
                sa_score_2 = self.calculateSAScore(mol_2, FpScores)
                sa_score.append([sa_score_1, sa_score_2])
        return sa_score
    

    @staticmethod
    def calculateSAScore(_mol, FpScores):
        # fragment score
        fp = rdMolDescriptors.GetMorganFingerprint(_mol, 2)  # 2 is the *radius* of the circular fingerprint
        fps = fp.GetNonzeroElements()
        score1 = 0.
        nf = 0
        for bitId, v in fps.items():
            nf += v
            sfp = bitId
            score1 += FpScores.get(sfp, -4) * v
        score1 /= nf

        # features score
        def numBridgeheadsAndSpiro(mol, ri=None):
            nSpiro = rdMolDescriptors.CalcNumSpiroAtoms(mol)
            nBridgehead = rdMolDescriptors.CalcNumBridgeheadAtoms(mol)
            return nBridgehead, nSpiro

        nAtoms = _mol.GetNumAtoms()
        nChiralCenters = len(Chem.FindMolChiralCenters(_mol, includeUnassigned=True))
        ri = _mol.GetRingInfo()
        nBridgeheads, nSpiro = numBridgeheadsAndSpiro(_mol, ri)
        nMacrocycles = 0
        for x in ri.AtomRings():
            if len(x) > 8:
                nMacrocycles += 1

        sizePenalty = nAtoms ** 1.005 - nAtoms
        stereoPenalty = math.log10(nChiralCenters + 1)
        spiroPenalty = math.log10(nSpiro + 1)
        bridgePenalty = math.log10(nBridgeheads + 1)
        macrocyclePenalty = 0.

        # ---------------------------------------
        # This differs from the paper, which defines:
        #  macrocyclePenalty = math.log10(nMacrocycles+1)
        # This form generates better results when 2 or more macrocycles are present
        if nMacrocycles > 0:
            macrocyclePenalty = math.log10(2)

        score2 = 0. - sizePenalty - stereoPenalty - spiroPenalty - bridgePenalty - macrocyclePenalty

        # correction for the fingerprint density
        # not in the original publication, added in version 1.1
        # to make highly symmetrical molecules easier to synthetise
        score3 = 0.
        if nAtoms > len(fps):
            score3 = math.log(float(nAtoms) / len(fps)) * .5

        sascore = score1 + score2 + score3

        # need to transform "raw" value into scale between 1 and 10
        min = -4.0
        max = 2.5
        sascore = 11. - (sascore - min + 1) / (max - min) * 9.
        # smooth the 10-end
        if sascore > 8.:
            sascore = 8. + math.log(sascore + 1. - 9.)
        if sascore > 10.:
            sascore = 10.0
        elif sascore < 1.:
            sascore = 1.0

        return sascore


    @staticmethod
    def score_Tg(Tg):
        if Tg > 250:
            score = 1.0
        elif Tg <= 50:
            score = 0.0
        else:
            score=(Tg - 50) / 200
        return score
    
    @staticmethod
    def score_P(P):
        if P < 3:
            score = 1.0
        elif P >= 8:
            score = 0.0
        else:
            score=1 - (P - 3) / 5
        return score
    
    @staticmethod
    def score_D(tanD):
        if tanD < 0.003:
            score = 1.0
        elif tanD >= 0.03:
            score = 0.0
        else:
            score=1 - (tanD - 0.003) / 0.027
        return score
    
    @staticmethod
    def score_SA(scoreSA):
        if scoreSA < 2:
            score = 1.0
        elif scoreSA >= 5:
            score = 0.0
        else:
            score = 1 - (scoreSA - 2) / 3
        return score
    