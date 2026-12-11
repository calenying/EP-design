import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn import preprocessing
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
import math

def predict(x2,x3):
    with tf.Session() as sess:
        model_file2=tf.train.latest_checkpoint('A2')
        saver2.restore(sess,model_file2)
        pred2 = sess.run(output5,feed_dict={X2:x2, X3:x3, keep_prob2:1,keep_prob3:1, keep_prob5:1, is_train: False})
    return pred2

if __name__ == "__main__":
    #Epoxy private
    train2=pd.read_csv('Mordred_epoxy_D_train.csv')
    val2=pd.read_csv('Mordred_epoxy_D_val.csv')
    test2=pd.read_csv('Mordred_epoxy_D_test.csv')
    x_train2=train2.iloc[:,1:-3]
    y_train2=train2.iloc[:,[-1]]
    x_val2=val2.iloc[:,1:-3]
    y_val2=val2.iloc[:,[-1]]
    x_test2=test2.iloc[:,1:-3]
    y_test2=test2.iloc[:,[-1]]

    mm_X2 = preprocessing.MinMaxScaler(feature_range=(-1, 1))  
    scaler_X2 = mm_X2.fit(x_train2)
    x_train_std2=scaler_X2.transform(x_train2)
    x_val_std2=scaler_X2.transform(x_val2)
    x_test_std2=scaler_X2.transform(x_test2)

    n_input2 = 25
    n_hidden_21 = 12
    n_hidden_22 = 12
    X2 = tf.placeholder("float", shape = [None, n_input2],name='X2')
    keep_prob2 = tf.placeholder(tf.float32, name='KP2')
    is_train = tf.placeholder(tf.bool, [], name='is_train')
    w21 = tf.Variable(tf.random_normal([n_input2,n_hidden_21],stddev=1,dtype=tf.float32),name='w21')
    w22 = tf.Variable(tf.random_normal([n_hidden_21,n_hidden_22],stddev=1,dtype=tf.float32),name='w22')
    b21 = tf.Variable(tf.random_normal([1,n_hidden_21],stddev=1,dtype=tf.float32),name='b21')
    b22 = tf.Variable(tf.random_normal([1,n_hidden_22],stddev=1,dtype=tf.float32),name='b22')
    hidden_21 = tf.nn.elu(tf.matmul(X2,tf.cast(w21,tf.float32))+tf.cast(b21,tf.float32))
    hidden_21_drop = tf.nn.dropout(hidden_21,keep_prob2)
    hidden_22 = tf.nn.elu(tf.matmul(hidden_21_drop,w22)+b22)
    hidden_22_drop = tf.nn.dropout(hidden_22,keep_prob2)


    #Share
    train31 = pd.read_csv('X1_transformed_train.csv')
    x_train31=train31.iloc[:,1:-1]

    train32=pd.read_csv('X2_transformed_train.csv')
    val32=pd.read_csv('X2_transformed_val.csv')
    test32=pd.read_csv('X2_transformed_test.csv')
    x_train32=train32.iloc[:,1:-1]
    y_train32=train32.iloc[:,[-1]]
    x_val32=val32.iloc[:,1:-1]
    y_val32=val32.iloc[:,[-1]]
    x_test32=test32.iloc[:,1:-1]
    y_test32=test32.iloc[:,[-1]]

    mm_X3 = preprocessing.MinMaxScaler(feature_range=(-1, 1))  
    scaler_X3 = mm_X3.fit(x_train31)
    x_train_std32=scaler_X3.transform(x_train32)
    x_val_std32=scaler_X3.transform(x_val32)
    x_test_std32=scaler_X3.transform(x_test32)

    n_input3 = 12
    n_hidden_31 = 10
    n_hidden_32 = 10
    X3 = tf.placeholder("float", shape = [None, n_input3],name='X3')
    keep_prob3 = tf.placeholder(tf.float32, name='KP3')
    w31 = tf.Variable(tf.random_normal([n_input3,n_hidden_31],stddev=1,dtype=tf.float32),name='w31')
    w32 = tf.Variable(tf.random_normal([n_hidden_31,n_hidden_32],stddev=1,dtype=tf.float32),name='w32')
    b31 = tf.Variable(tf.random_normal([1,n_hidden_31],stddev=1,dtype=tf.float32),name='b31')
    b32 = tf.Variable(tf.random_normal([1,n_hidden_32],stddev=1,dtype=tf.float32),name='b32')
    hidden_31 = tf.nn.elu(tf.matmul(X3,tf.cast(w31,tf.float32))+tf.cast(b31,tf.float32))
    hidden_31_drop = tf.nn.dropout(hidden_31,keep_prob3)
    hidden_32 = tf.nn.elu(tf.matmul(hidden_31_drop,w32)+b32)
    hidden_32_drop = tf.nn.dropout(hidden_32,keep_prob3)


    #Merged
    input_5=tf.concat([hidden_22_drop,hidden_32_drop],axis=1)
    n_hidden_51=8
    n_hidden_52=8
    n_output5=1
    y5 = tf.placeholder("float", shape = [None, n_output5],name='y5')
    keep_prob5 = tf.placeholder(tf.float32, name='KP5')
    w51 = tf.Variable(tf.random_normal([n_hidden_22+n_hidden_32,n_hidden_51],stddev=1,dtype=tf.float32),name='w51')
    w52 = tf.Variable(tf.random_normal([n_hidden_51,n_hidden_52],stddev=1,dtype=tf.float32),name='w52')
    w53 = tf.Variable(tf.random_normal([n_hidden_52,n_output5],stddev=1,dtype=tf.float32),name='w53')
    b51 = tf.Variable(tf.random_normal([1,n_hidden_51],stddev=1,dtype=tf.float32),name='b51')
    b52 = tf.Variable(tf.random_normal([1,n_hidden_52],stddev=1,dtype=tf.float32),name='b52')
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
    learning_rate5 = tf.train.exponential_decay(learning_rate=0.003, global_step=global_step, decay_steps=10, decay_rate=0.95, staircase=True)
    with tf.name_scope('training_op5'): 
        update_ops = tf.get_collection(tf.GraphKeys.UPDATE_OPS)
        with tf.control_dependencies(update_ops):
            training_op5 = tf.train.AdamOptimizer(learning_rate5).minimize(loss5)


    #Train
    n_epochs2=100
    batch_size=100
    init = tf.global_variables_initializer()
    loss_min2=float('inf')
    saver2=tf.train.Saver(max_to_keep=1)
    test_MSE1 = []
    test_MSE2 = []

    with tf.Session() as sess:
        init.run()
        for epoch in range(n_epochs2):
            for i in range(len(x_train_std2)):
                start2 = (i*batch_size)%len(x_train_std2)
                end2 = np.min([start2+batch_size,len(x_train_std2)])
                sess.run(training_op5, feed_dict={X2:x_train_std2[start2:end2],X3:x_train_std32[start2:end2],
                                                    y5:y_train2[start2:end2],
                                                    keep_prob2: 0.9,keep_prob3: 0.9, keep_prob5: 0.9,is_train: True})
            train_MSE2 = sess.run(loss5,feed_dict={X2:x_train_std2,X3:x_train_std32,
                                                    y5:y_train2,
                                                    keep_prob2: 1,keep_prob3: 1, keep_prob5: 1,is_train: False})
            test_MSE2 = sess.run(loss5,feed_dict={X2:x_val_std2,X3:x_val_std32,
                                                    y5:y_val2,
                                                    keep_prob2: 1,keep_prob3: 1, keep_prob5: 1,is_train: False})
            print(epoch, "Train:", train_MSE2, "Test:", test_MSE2)
            if test_MSE2<loss_min2:
                loss_min2=test_MSE2
                saver2.save(sess,'A2/ANN')


    #Result
    y_train_pred2 = predict(x_train_std2,x_train_std32)
    y_val_pred2 = predict(x_val_std2,x_val_std32)
    y_test_pred2 = predict(x_test_std2,x_test_std32)

    print("Train")
    print("MAE:",mean_absolute_error(y_train2,y_train_pred2))
    print("RMSE:",math.sqrt(mean_squared_error(y_train2,y_train_pred2)))
    print("R2:",r2_score(y_train2,y_train_pred2))

    print("Val")
    print("MAE:",mean_absolute_error(y_val2,y_val_pred2))
    print("RMSE:",math.sqrt(mean_squared_error(y_val2,y_val_pred2)))
    print("R2:",r2_score(y_val2,y_val_pred2))

    print("Test")
    print("MAE:",mean_absolute_error(y_test2,y_test_pred2))
    print("RMSE:",math.sqrt(mean_squared_error(y_test2,y_test_pred2)))
    print("R2:",r2_score(y_test2,y_test_pred2))

    path='A2'
    y_train2_save = pd.DataFrame(data=y_train2)
    y_val2_save = pd.DataFrame(data=y_val2)
    y_test2_save = pd.DataFrame(data=y_test2)
    y_train2_save.to_csv(path+'/y_train.csv')
    y_val2_save.to_csv(path+'/y_val.csv')
    y_test2_save.to_csv(path+'/y_test.csv')

    y_train2_pred_save = pd.DataFrame(data=y_train_pred2)
    y_val2_pred_save = pd.DataFrame(data=y_val_pred2)
    y_test2_pred_save = pd.DataFrame(data=y_test_pred2)
    y_train2_pred_save.to_csv(path+'/y_train_pred.csv')
    y_val2_pred_save.to_csv(path+'/y_val_pred.csv')
    y_test2_pred_save.to_csv(path+'/y_test_pred.csv')

    reader = tf.train.NewCheckpointReader(path+'/ANN')
    all_variables = reader.get_variable_to_shape_map()
    w1_s = reader.get_tensor("w21")
    w2_s = reader.get_tensor("w22")
    w3_s = reader.get_tensor("w31")
    w4_s = reader.get_tensor("w32")
    w5_s = reader.get_tensor("w51")
    w6_s = reader.get_tensor("w52")
    w7_s = reader.get_tensor("w53")
    b1_s = reader.get_tensor("b21")
    b2_s = reader.get_tensor("b22")
    b3_s = reader.get_tensor("b31")
    b4_s = reader.get_tensor("b32")
    b5_s = reader.get_tensor("b51")
    b6_s = reader.get_tensor("b52")
    b7_s = reader.get_tensor("b53")

    w1_r = pd.DataFrame(w1_s)
    w1_r.to_csv(path+'/w21.csv',index=False)
    w2_r = pd.DataFrame(w2_s)
    w2_r.to_csv(path+'/w22.csv',index=False)
    w3_r = pd.DataFrame(w3_s)
    w3_r.to_csv(path+'/w31.csv',index=False)
    w4_r = pd.DataFrame(w4_s)
    w4_r.to_csv(path+'/w32.csv',index=False)
    w5_r = pd.DataFrame(w5_s)
    w5_r.to_csv(path+'/w51.csv',index=False)
    w6_r = pd.DataFrame(w6_s)
    w6_r.to_csv(path+'/w52.csv',index=False)
    w7_r = pd.DataFrame(w7_s)
    w7_r.to_csv(path+'/w53.csv',index=False)
    b1_r = pd.DataFrame(b1_s)
    b1_r.to_csv(path+'/B21.csv',index=False)
    b2_r = pd.DataFrame(b2_s)
    b2_r.to_csv(path+'/B22.csv',index=False)
    b3_r = pd.DataFrame(b3_s)
    b3_r.to_csv(path+'/B31.csv',index=False)
    b4_r = pd.DataFrame(b4_s)
    b4_r.to_csv(path+'/B32.csv',index=False)
    b5_r = pd.DataFrame(b5_s)
    b5_r.to_csv(path+'/B51.csv',index=False)
    b6_r = pd.DataFrame(b6_s)
    b6_r.to_csv(path+'/B52.csv',index=False)
    b7_r = pd.DataFrame(b7_s)
    b7_r.to_csv(path+'/B53.csv',index=False)