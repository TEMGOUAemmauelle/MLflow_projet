import tensorflow as tf
from tensorflow import keras
import numpy as np



# Chargement du jeu de d o n n e s MNIST
( x_train , y_train ) , ( x_test , y_test ) = keras.datasets.mnist.load_data()

# Normalisation des d o n n e s
x_train = x_train.astype( " float32 " ) / 255.0
x_test = x_test.astype( " float32 " ) / 255.0

# Redimensionnement des images pour les r s e a u x fully - connected
x_train = x_train.reshape(60000 , 784)
x_test = x_test.reshape(10000 , 784)

# Construction du m o d l e
model = keras.Sequential([ keras.layers.Dense(512 , activation = 'relu ' , input_shape =(784 ,) ) ,keras.layers.Dropout(0.2) ,keras.layers.Dense(10 , activation = 'softmax ') ])

# Compilation du m o d l e
model.compile (optimizer = 'adam ' ,loss = 'spar s e _ c a t e g o r i c a l _ c r o s s e n t r o p y ',
metrics =[ 'accuracy '])

# Entrainement du m o d l e
history = model.fit (x_train ,y_train ,epochs =5 ,batch_size =128 ,validation_split =0.1)

# valuation du m o d l e
test_loss , test_acc = model.evaluate ( x_test , y_test )
print(f" P r c i s i o n sur les d o n n e s de test : { test_acc :.4 f } " )


# Sauvegarde du m o d l e
model.save( " mnist_model . h5 " )
print ( " M o d l e s a u v e g a r d sous mnist_model . h5 " )