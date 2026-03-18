import sagemaker
from sagemaker.estimator import Estimator
import os

def get_deepar_estimator(role, sagemaker_session, instance_type="ml.p3.2xlarge", instance_count=1):
    """
    Returns a configured SageMaker Estimator for the built-in Amazon DeepAR algorithm.
    """
    # Retrieve the DeepAR container URI for the current region
    region = sagemaker_session.boto_region_name
    image_uri = sagemaker.image_uris.retrieve(
        framework="forecasting-deepar", 
        region=region,
        version="1"
    )
    
    estimator = Estimator(
        image_uri=image_uri,
        role=role,
        sagemaker_session=sagemaker_session,
        instance_count=instance_count,
        instance_type=instance_type,
        output_path=f"s3://{sagemaker_session.default_bucket()}/deepar-revenue-forecast/output"
    )
    
    # Set DeepAR hyperparameters as per architecture document
    # Using negative-binomial likelihood since revenue might be modelled as count/discrete or 
    # we can use gaussian/student-T. The docs say `negative-binomial`.
    estimator.set_hyperparameters(
        time_freq="M",
        prediction_length="12",
        context_length="24",
        likelihood="negative-binomial",
        num_cells="60", # Between 40-80
        num_layers="2", # 2-3
        epochs="100",
        early_stopping_patience="10",
        mini_batch_size="64",
        learning_rate="1e-3"
    )
    
    return estimator

if __name__ == "__main__":
    # This module is primarily to be imported by the SageMaker Pipeline script.
    # However, it can be tested locally by calling get_deepar_estimator.
    print("Revenue Model Evaluator definition")
