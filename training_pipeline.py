from zenml import Model, pipeline
from steps.data_ingestion_step import data_ingestion_step
from steps.handle_missing_values_step import handle_missing_values_step
from steps.feature_engineering_step import feature_engineering_step
from steps.outlier_detection_step import outlier_detection_step
from steps.data_splitter_step import data_splitter_step
from steps.model_building_step import model_building_step
from steps.model_evaluator_step import model_evaluator_step

@pipeline(
    model = Model(
        name="fraud_detector",
    ),
)

def ml_pipeline(file_path:str):
    
    raw_data = data_ingestion_step(
        file_path = "/mnt/c/Users/HomePC/Documents/PYTHON/Credit_Card_Fraud_Detection- MLOps Project/fraudTest.zip"
    )
    
    #Handling missing values
    cleaned_data = handle_missing_values_step(raw_data)
    
    #Feature engineering on data
    engineered_data = feature_engineering_step(
        cleaned_data, strategy="standard", features = ["amt","lat","long"]
    )
    
    #Detecting outliers
    final_data = outlier_detection_step(engineered_data)
    
    #Splitting data into train and test set
    X_train, X_test, y_train, y_test = data_splitter_step(
        final_data, target_column="is_fraud"
    )
    
    #Model building
    model = model_building_step(X_train=X_train, y_train=y_train)
    
    #Model evaluator
    evalution_metrics, mse = model_evaluator_step(
        trained_model = model, X_test=X_test, y_test=y_test
    )
    return model

if __name__=="__main__":
    run = ml_pipeline()