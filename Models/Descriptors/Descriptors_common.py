import pandas as pd


if __name__ == "__main__":
    train1=pd.read_csv("Mordred_line_chubu_train.csv")
    X1=train1.iloc[:,:-3]
    col_1=X1.columns
    train2=pd.read_csv("Mordred_epoxy_EP_chubu_train.csv")
    X2=train2.iloc[:,:-3]
    col_2=X2.columns

    double=[]
    for i in range(len(col_1)):
        for j in range(len(col_2)):
            if col_1[i]==col_2[j]:
                double.append(col_2[j])

    train1[double].to_csv('TCA/Mordred_LINE_EP_common_train.csv')
    train2[double].to_csv('TCA/Mordred_epoxy_EP_common_train.csv')