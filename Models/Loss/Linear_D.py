import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn import preprocessing
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
import math

def predict(x1,x3):
    with tf.Session() as sess:
        model_file1=tf.train.latest_checkpoint('A1')
        saver1.restore(sess,model_file1)
        pred1 = sess.run(output4,feed_dict={X1:x1, X3:x3, keep_prob1:1,keep_prob3:1, keep_prob4:1, is_train: False})
    return pred1


if __name__ == "__main__":
    # Linear private
    train1=pd.read_csv('Mordred_D_line_train.csv')
    val1=pd.read_csv('Mordred_D_line_val.csv')
    test1=pd.read_csv('Mordred_D_line_test.csv')
    x_train1=train1.iloc[:,1:-3]
    y_train1=train1.iloc[:,[-1]]
    x_val1=val1.iloc[:,1:-3]
    y_val1=val1.iloc[:,[-1]]
    x_test1=test1.iloc[:,1:-3]
    y_test1=test1.iloc[:,[-1]]

    mm_X1 = preprocessing.MinMaxScaler(feature_range=(-1, 1))  
    scaler_X1 = mm_X1.fit(x_train1)
    x_train_std1=scaler_X1.transform(x_train1)
    x_val_std1=scaler_X1.transform(x_val1)
    x_test_std1=scaler_X1.transform(x_test1)

    n_input1 = 50
    n_hidden_11 = 20
    n_hidden_12 = 20
    X1 = tf.placeholder("float", shape = [None, n_input1],name='X1')
    keep_prob1 = tf.placeholder(tf.float32, name='KP1')
    is_train = tf.placeholder(tf.bool, [], name='is_train')
    w11 = tf.Variable(tf.random_normal([n_input1,n_hidden_11],stddev=1,dtype=tf.float32),name='w11')
    w12 = tf.Variable(tf.random_normal([n_hidden_11,n_hidden_12],stddev=1,dtype=tf.float32),name='w12')
    b11 = tf.Variable(tf.random_normal([1,n_hidden_11],stddev=1,dtype=tf.float32),name='b11')
    b12 = tf.Variable(tf.random_normal([1,n_hidden_12],stddev=1,dtype=tf.float32),name='b12')
    hidden_11 = tf.nn.elu(tf.matmul(X1,w11)+b11)
    hidden_11_drop = tf.nn.dropout(hidden_11,keep_prob1)
    hidden_12 = tf.nn.elu(tf.matmul(hidden_11_drop,w12)+b12)
    hidden_12_drop = tf.nn.dropout(hidden_12,keep_prob1)


    #Share
    train31=pd.read_csv('X1_transformed_train.csv')
    val31=pd.read_csv('X1_transformed_val.csv')
    test31=pd.read_csv('X1_transformed_test.csv')
    x_train31=train31.iloc[:,1:-1]
    y_train31=train31.iloc[:,[-1]]
    x_val31=val31.iloc[:,1:-1]
    y_val31=val31.iloc[:,[-1]]
    x_test31=test31.iloc[:,1:-1]
    y_test31=test31.iloc[:,[-1]]

    mm_X3 = preprocessing.MinMaxScaler(feature_range=(-1, 1))  
    scaler_X3 = mm_X3.fit(x_train31)
    x_train_std31=scaler_X3.transform(x_train31)
    x_val_std31=scaler_X3.transform(x_val31)
    x_test_std31=scaler_X3.transform(x_test31)

    n_input3 = 12
    n_hidden_31 = 10
    n_hidden_32 = 10
    X3 = tf.placeholder("float", shape = [None, n_input3],name='X3')
    keep_prob3 = tf.placeholder(tf.float32, name='KP3')
    w31 = tf.Variable(tf.random_normal([n_input3,n_hidden_31],stddev=1,dtype=tf.float32),name='w31')
    w32 = tf.Variable(tf.random_normal([n_hidden_31,n_hidden_32],stddev=1,dtype=tf.float32),name='w32')
    b31 = tf.Variable(tf.random_normal([1,n_hidden_31],stddev=1,dtype=tf.float32),name='b31')
    b32 = tf.Variable(tf.random_normal([1,n_hidden_32],stddev=1,dtype=tf.float32),name='b32')
    hidden_31 = tf.nn.elu(tf.matmul(X3,w31)+b31)
    hidden_31_drop = tf.nn.dropout(hidden_31,keep_prob3)
    hidden_32 = tf.nn.elu(tf.matmul(hidden_31_drop,w32)+b32)
    hidden_32_drop = tf.nn.dropout(hidden_32,keep_prob3)


    #Merged
    input_4=tf.concat([hidden_11_drop,hidden_31_drop],axis=1)
    n_hidden_41=16
    n_hidden_42=16
    n_output4=1
    y4 = tf.placeholder("float", shape = [None, n_output4],name='y4')
    keep_prob4 = tf.placeholder(tf.float32, name='KP4')
    w41 = tf.Variable(tf.random_normal([n_hidden_12+n_hidden_32,n_hidden_41],stddev=1,dtype=tf.float32),name='w41')
    w42 = tf.Variable(tf.random_normal([n_hidden_41,n_hidden_42],stddev=1,dtype=tf.float32),name='w42')
    w43 = tf.Variable(tf.random_normal([n_hidden_42,n_output4],stddev=1,dtype=tf.float32),name='w43')
    b41 = tf.Variable(tf.random_normal([1,n_hidden_41],stddev=1,dtype=tf.float32),name='b41')
    b42 = tf.Variable(tf.random_normal([1,n_hidden_42],stddev=1,dtype=tf.float32),name='b42')
    b43 = tf.Variable(tf.random_normal([1,n_output4],stddev=1,dtype=tf.float32),name='b43')
    hidden_41 = tf.nn.elu(tf.matmul(input_4,w41)+b41)
    hidden_41_BN=tf.layers.batch_normalization(hidden_41,training=is_train)
    hidden_41_drop = tf.nn.dropout(hidden_41_BN,keep_prob4)
    hidden_42 = tf.nn.elu(tf.matmul(hidden_41_drop,w42)+b42)
    hidden_42_BN=tf.layers.batch_normalization(hidden_42,training=is_train)
    hidden_42_drop = tf.nn.dropout(hidden_42_BN,keep_prob4)
    output4 = tf.matmul(hidden_42_drop,w43)+b43

    loss4 = tf.reduce_mean(tf.square(output4-y4),name='LOSS4')
    global_step = tf.Variable(0, trainable = False)
    learning_rate4 = tf.train.exponential_decay(learning_rate=0.004, global_step=global_step, decay_steps=10, decay_rate=0.95, staircase=True)
    with tf.name_scope('training_op4'): 
        update_ops = tf.get_collection(tf.GraphKeys.UPDATE_OPS)
        with tf.control_dependencies(update_ops):
            training_op4 = tf.train.AdamOptimizer(learning_rate4).minimize(loss4)


    #Train
    n_epochs1=100
    batch_size=200

    init = tf.global_variables_initializer()
    loss_min1=float('inf')
    saver1=tf.train.Saver(max_to_keep=1)
    train_MSE1 = []
    test_MSE1 = []

    with tf.Session() as sess:
        init.run()
        for epoch in range(n_epochs1):
            for i in range(len(x_train_std1)):
                start1 = (i*batch_size)%len(x_train_std1)
                end1 = np.min([start1+batch_size,len(x_train_std1)])
                sess.run(training_op4, feed_dict={X1:x_train_std1[start1:end1],X3:x_train_std31[start1:end1],
                                                  y4:y_train1[start1:end1],
                                                  keep_prob1: 0.9,keep_prob3: 0.9, keep_prob4: 0.9, is_train:True})
            train_MSE1 = sess.run(loss4,feed_dict={X1:x_train_std1,X3:x_train_std31,
                                                   y4:y_train1,
                                                   keep_prob1: 1,keep_prob3: 1,keep_prob4: 1, is_train:False})
            test_MSE1 = sess.run(loss4,feed_dict={X1:x_val_std1,X3:x_val_std31,
                                                  y4:y_val1,
                                                  keep_prob1: 1,keep_prob3: 1,keep_prob4: 1, is_train:False})
            print(epoch, "Train:", train_MSE1, "Test:", test_MSE1)
            if test_MSE1<loss_min1:
                print(epoch)
                loss_min1=test_MSE1
                saver1.save(sess,'A1/ANN')


    #Result
    y_train_pred1 = predict(x_train_std1,x_train_std31)
    y_val_pred1 = predict(x_val_std1,x_val_std31)
    y_test_pred1 = predict(x_test_std1,x_test_std31)

    print("Train")
    print("MAE:",mean_absolute_error(y_train1,y_train_pred1))
    print("RMSE:",math.sqrt(mean_squared_error(y_train1,y_train_pred1)))
    print("R2:",r2_score(y_train1,y_train_pred1))

    print("Val")
    print("MAE:",mean_absolute_error(y_val1,y_val_pred1))
    print("RMSE:",math.sqrt(mean_squared_error(y_val1,y_val_pred1)))
    print("R2:",r2_score(y_val1,y_val_pred1))

    print("Test")
    print("MAE:",mean_absolute_error(y_test1,y_test_pred1))
    print("RMSE:",math.sqrt(mean_squared_error(y_test1,y_test_pred1)))
    print("R2:",r2_score(y_test1,y_test_pred1))

    path='A1'
    y_train1_save = pd.DataFrame(data=y_train1)
    y_val1_save = pd.DataFrame(data=y_val1)
    y_test1_save = pd.DataFrame(data=y_test1)
    y_train1_save.to_csv(path+'/y_train.csv')
    y_val1_save.to_csv(path+'/y_val.csv')
    y_test1_save.to_csv(path+'/y_test.csv')

    y_train1_pred_save = pd.DataFrame(data=y_train_pred1)
    y_val1_pred_save = pd.DataFrame(data=y_val_pred1)
    y_test1_pred_save = pd.DataFrame(data=y_test_pred1)
    y_train1_pred_save.to_csv(path+'/y_train_pred.csv')
    y_val1_pred_save.to_csv(path+'/y_val_pred.csv')
    y_test1_pred_save.to_csv(path+'/y_test_pred.csv')

    reader = tf.train.NewCheckpointReader(path+'/ANN')
    all_variables = reader.get_variable_to_shape_map()
    w1_s = reader.get_tensor("w31")
    w2_s = reader.get_tensor("w32")
    b1_s = reader.get_tensor("b31")
    b2_s = reader.get_tensor("b32")
    w1_r = pd.DataFrame(w1_s)
    w1_r.to_csv(path+'/w31.csv',index=False)
    w2_r = pd.DataFrame(w2_s)
    w2_r.to_csv(path+'/w32.csv',index=False)
    b1_r = pd.DataFrame(b1_s)
    b1_r.to_csv(path+'/B31.csv',index=False)
    b2_r = pd.DataFrame(b2_s)
    b2_r.to_csv(path+'/B32.csv',index=False)