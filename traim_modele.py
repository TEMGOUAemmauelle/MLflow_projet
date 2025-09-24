import mlflow
import mlflow.tensorflow

#Variables pour les p a r a m t r e s
EPOCHS = 5
BATCH_SIZE = 128
DROPOUT_RATE = 0.2

# Lancement de la session de suivi MLflow
with mlflow.start_run () :
# Enregistrement desparam tres

    mlflow.log_param ( " epochs " , EPOCHS )
    mlflow.log_param ( " batch_size " , BATCH_SIZE )
    mlflow.log_param ( " dropout_rate " , DROPOUT_RATE )

# Construction et e n t r a n e m e n t du m o d l e ( utiliser les variablesd finies)
# ...
# Enregistrement des m t r i q u e s
mlflow.log_metric( " test_accuracy " , test_acc )

# Enregistrement du m o d l e complet
mlflow.keras.log_model( model , " mnist - model " )