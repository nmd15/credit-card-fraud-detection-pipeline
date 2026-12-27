from zenml import pipeline
from pipelines.training_pipeline import ml_pipeline
from steps.predictor import predictor
from steps.prediction_service_loader import prediction_service_loader
from steps.model_loader import model_loader
from zenml.integrations.mlflow.model_deployers import mlflow_model_deployer_step

@pipeline
def continuous_deployment_pipeline():
    
    model_name = ml_pipeline()
    
    #Retraining the model and deploying it to the server
    mlflow_model_deployer_step(workers=3, deploy_dicision=True, model=model_name)
    
@pipeline(enable_cache=False)
def inference_pipeline():
    
    input_batch = model_loader()
    
    
    #Loading the model to a deployment service
    model_deployment_service = prediction_service_loader(
        pipeline_name="continuous_deployment_pipeline",
        step_name="mlflow_model_deployer_step",
    )
    
    predictor(service=model_deployment_service, input_data=input_batch)    