import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn import preprocessing
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from sklearn.model_selection import KFold
import math


def fold(x_train_p,x_train_s,x_train_sl,y_train,Np,Ns,Nm,Lr,Batch):
    n_input2 = 25
    n_hidden_2 = Np
    X2 = tf.placeholder("float", shape = [None, n_input2],name='X2')
    keep_prob2 = tf.placeholder(tf.float32, name='KP2')
    is_train = tf.placeholder(tf.bool, [], name='is_train')
    w21 = tf.Variable(tf.random_normal([n_input2,n_hidden_2],stddev=1,dtype=tf.float32),name='w21')
    b21 = tf.Variable(tf.random_normal([1,n_hidden_2],stddev=1,dtype=tf.float32),name='b21')
    #w22 = tf.Variable(tf.random_normal([n_hidden_2,n_hidden_2],stddev=1,dtype=tf.float32),name='w22')
    #b22 = tf.Variable(tf.random_normal([1,n_hidden_2],stddev=1,dtype=tf.float32),name='b22')
    hidden_21 = tf.nn.elu(tf.matmul(X2,w21)+b21)
    hidden_21_drop = tf.nn.dropout(hidden_21,keep_prob2)
    #hidden_22 = tf.nn.elu(tf.matmul(hidden_21_drop,w22)+b22)
    #hidden_22_drop = tf.nn.dropout(hidden_22,keep_prob2)

    n_input3 = 12
    n_hidden_3 = Ns
    X3 = tf.placeholder("float", shape = [None, n_input3],name='X3')
    keep_prob3 = tf.placeholder(tf.float32, name='KP3')
    w31 = tf.Variable(tf.random_normal([n_input3,n_hidden_3],stddev=1,dtype=tf.float32),name='w31')
    b31 = tf.Variable(tf.random_normal([1,n_hidden_3],stddev=1,dtype=tf.float32),name='b31')
    #w32 = tf.Variable(tf.random_normal([n_hidden_3,n_hidden_3],stddev=1,dtype=tf.float32),name='w32')
    #b32 = tf.Variable(tf.random_normal([1,n_hidden_3],stddev=1,dtype=tf.float32),name='b32')
    hidden_31 = tf.nn.elu(tf.matmul(X3,tf.cast(w31,tf.float32))+tf.cast(b31,tf.float32))
    hidden_31_drop = tf.nn.dropout(hidden_31,keep_prob3)
    #hidden_32 = tf.nn.elu(tf.matmul(hidden_31_drop,w32)+b32)
    #hidden_32_drop = tf.nn.dropout(hidden_32,keep_prob3)

    input_5=tf.concat([hidden_21_drop,hidden_31_drop],axis=1)
    n_hidden_5=Nm
    n_output5=1
    y5 = tf.placeholder("float", shape = [None, n_output5],name='y5')
    keep_prob5 = tf.placeholder(tf.float32, name='KP5')
    w51 = tf.Variable(tf.random_normal([n_hidden_2+n_hidden_3,n_hidden_5],stddev=1,dtype=tf.float32),name='w51')
    w52 = tf.Variable(tf.random_normal([n_hidden_5,n_hidden_5],stddev=1,dtype=tf.float32),name='w52')
    w53 = tf.Variable(tf.random_normal([n_hidden_5,n_output5],stddev=1,dtype=tf.float32),name='w53')
    b51 = tf.Variable(tf.random_normal([1,n_hidden_5],stddev=1,dtype=tf.float32),name='b51')
    b52 = tf.Variable(tf.random_normal([1,n_hidden_5],stddev=1,dtype=tf.float32),name='b52')
    b53 = tf.Variable(tf.random_normal([1,n_output5],stddev=1,dtype=tf.float32),name='b53')
    hidden_51 = tf.nn.elu(tf.matmul(input_5,w51)+b51)
    hidden_51_BN=tf.layers.batch_normalization(hidden_51,training=is_train)
    hidden_51_drop = tf.nn.dropout(hidden_51_BN,keep_prob5)
    hidden_52 = tf.nn.elu(tf.matmul(hidden_51_drop,w52)+b52)
    hidden_52_BN=tf.layers.batch_normalization(hidden_52,training=is_train)
    hidden_52_drop = tf.nn.dropout(hidden_52_BN,keep_prob5)
    output5 = tf.matmul(hidden_52_drop,w53)+b53

    loss5 = tf.reduce_mean(tf.square(output5-y5),name='LOSS5')
    global_step = tf.Variable(0, trainable = False)
    learning_rate5 = tf.train.exponential_decay(learning_rate=Lr, global_step=global_step, decay_steps=10, decay_rate=0.95, staircase=True)
    with tf.name_scope('training_op5'): 
        update_ops = tf.get_collection(tf.GraphKeys.UPDATE_OPS)
        with tf.control_dependencies(update_ops):
            training_op5 = tf.train.AdamOptimizer(learning_rate5).minimize(loss5)
    n_epochs=100
    batch_size=Batch
    
    R2s=[]
    MAEs=[]
    RMSEs=[]
    skfolds=KFold(n_splits=5,shuffle=True)
    for train_index,test_index in skfolds.split(x_train_p,y_train):
        x_trainp_folds=x_train_p.values[train_index,:]
        x_testp_fold=x_train_p.values[test_index,:]
        x_trains_folds=x_train_s.values[train_index,:]
        x_tests_fold=x_train_s.values[test_index,:]
        y_train_folds=y_train.values[train_index,:]
        y_test_fold=y_train.values[test_index,:]

        mm_Xp = preprocessing.MinMaxScaler(feature_range=(-1, 1))
        mm_Xs = preprocessing.MinMaxScaler(feature_range=(-1, 1))
        scaler_Xp = mm_Xp.fit(x_trainp_folds)
        scaler_Xs = mm_Xs.fit(x_train_sl)
        x_trainp_std=scaler_Xp.transform(x_trainp_folds)
        x_testp_std=scaler_Xp.transform(x_testp_fold)
        x_trains_std=scaler_Xs.transform(x_trains_folds)
        x_tests_std=scaler_Xs.transform(x_tests_fold)
        
        init_f = tf.global_variables_initializer()
        loss_min_f=float('inf')
        saver_f=tf.train.Saver(max_to_keep=1)
        test_MSE_f = []
        
        with tf.Session() as sess:
            init_f.run()
            for epoch in range(n_epochs):
                for i in range(len(x_trainp_folds)):
                    start1 = (i*batch_size)%len(x_trainp_folds)
                    end1 = np.min([start1+batch_size,len(x_trainp_folds)])
                    sess.run(training_op5, feed_dict={X2:x_trainp_std[start1:end1], X3:x_trains_std[start1:end1], y5:y_train_folds[start1:end1], 
                                                      keep_prob2: 0.8,keep_prob3: 0.8, keep_prob5: 0.8, is_train:True})
                    train_MSE_f = sess.run(loss5,feed_dict={X2:x_trainp_std,X3:x_trains_std,y5:y_train_folds,
                                                            keep_prob2: 1,keep_prob3: 1,keep_prob5: 1, is_train:False})
                    test_MSE_f = sess.run(loss5,feed_dict={X2:x_testp_std,X3:x_tests_std,y5:y_test_fold,
                                                           keep_prob2: 1,keep_prob3: 1,keep_prob5: 1, is_train:False})
                if test_MSE_f<loss_min_f:
                    loss_min_f=test_MSE_f
                    saver_f.save(sess,'Opt/ANN-F')
                    
        with tf.Session() as sess:
            model_file_f=tf.train.latest_checkpoint('Opt')
            saver_f.restore(sess,model_file_f)
            pred = sess.run(output5,feed_dict={X2:x_testp_std, X3:x_tests_std, keep_prob2:1,keep_prob3:1, keep_prob5:1, is_train:False})
        
        test_MAE=mean_absolute_error(y_test_fold,pred)
        MAEs.append(test_MAE)
        test_RMSE=math.sqrt(mean_squared_error(y_test_fold,pred))
        RMSEs.append(test_RMSE)
        test_R2=r2_score(y_test_fold,pred)
        R2s.append(test_R2)
        
    return np.mean(RMSEs),np.mean(MAEs),np.mean(R2s)

if __name__ == "__main__":
    #Epoxy private
    train2=pd.read_csv('Mordred_epoxy_P_train.csv')
    x_train2=train2.iloc[:,1:-3]
    y_train2=train2.iloc[:,[-1]]

    #Share
    train31 = pd.read_csv('X1_transformed_train.csv')
    x_train31=train31.iloc[:,1:-1]
    train32=pd.read_csv('X2_transformed_train.csv')
    x_train32=train32.iloc[:,1:-1]
    y_train32=train32.iloc[:,[-1]]

    Np=20 #20 16 12 ...
    Ns=12 #12 10 8 ...
    Nm=16 #16 12 10 8 ...
    Lr=0.001 # 0.001 0.002 0.003 ...
    Batch=50 # 50 100 150 200
    for i in range(10):
        Results=fold(x_train2,y_train2,x_train31,x_train32,Np,Ns,Nm,Lr,Batch)
        print(Results)