import os
import sagemaker
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.steps import ProcessingStep, TrainingStep
from sagemaker.workflow.step_collections import RegisterModel
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.conditions import ConditionGreaterThanOrEqualTo
from sagemaker.workflow.functions import JsonGet

from sagemaker.xgboost.estimator import XGBoost
from sagemaker.processing import ScriptProcessor, ProcessingInput, ProcessingOutput
from sagemaker.inputs import TrainingInput

def get_pipeline(
    region,
    role,
    default_bucket,
    pipeline_name="BillingForecastingPipeline"
):
    sagemaker_session = sagemaker.Session(default_bucket=default_bucket)
    
    # 1. Feature Engineering step (mocked here as standard Preprocessing, though architecture uses Glue)
    # The SDK also supports GlueStep
    
    # 2. Train Churn Model (Step 2a)
    xgb_churn = XGBoost(
        entry_point="churn_model.py",
        source_dir="training",
        framework_version="1.7-1",
        hyperparameters={"max_depth": 5, "eta": 0.1, "num_round": 200},
        role=role,
        instance_count=1,
        instance_type="ml.m5.4xlarge"
    )
    
    step_train_churn = TrainingStep(
        name="TrainChurnModel",
        estimator=xgb_churn,
        inputs={
            "train": TrainingInput(f"s3://{default_bucket}/data/churn_train", content_type="csv"),
            "validation": TrainingInput(f"s3://{default_bucket}/data/churn_val", content_type="csv")
        }
    )
    
    # 3. Train Block Model (Step 2b) - parallel
    xgb_block = XGBoost(
        entry_point="block_model.py",
        source_dir="training",
        framework_version="1.7-1",
        hyperparameters={"max_depth": 6, "eta": 0.05, "num_round": 300, "scale_pos_weight": 5.0},
        role=role,
        instance_count=1,
        instance_type="ml.m5.4xlarge"
    )
    
    step_train_block = TrainingStep(
        name="TrainBlockModel",
        estimator=xgb_block,
        inputs={
            "train": TrainingInput(f"s3://{default_bucket}/data/block_train", content_type="csv"),
            "validation": TrainingInput(f"s3://{default_bucket}/data/block_val", content_type="csv")
        }
    )
    
    # 4. Evaluate Churn Model
    script_eval = ScriptProcessor(
        image_uri=sagemaker.image_uris.retrieve("sklearn", region, "1.2-1"),
        command=["python3"],
        instance_type="ml.m5.xlarge",
        instance_count=1,
        base_job_name="script-eval-churn",
        role=role,
    )
    
    step_eval_churn = ProcessingStep(
        name="EvaluateChurnModel",
        processor=script_eval,
        inputs=[
            ProcessingInput(source=step_train_churn.properties.ModelArtifacts.S3ModelArtifacts, destination="/opt/ml/processing/model"),
            ProcessingInput(source=f"s3://{default_bucket}/data/churn_test", destination="/opt/ml/processing/test")
        ],
        outputs=[
            ProcessingOutput(output_name="evaluation", source="/opt/ml/processing/evaluation")
        ],
        code="evaluation/evaluate.py"
    )
    
    # 5. Conditional Registration
    cond_lte = ConditionGreaterThanOrEqualTo(
        left=JsonGet(
            step_name=step_eval_churn.name,
            property_file=step_eval_churn.properties.ProcessingOutputConfig.Outputs["evaluation"].S3Output,
            json_path="binary_classification_metrics.pr_auc.value"
        ),
        right=0.7 # PR-AUC threshold
    )
    
    step_register_churn = RegisterModel(
        name="RegisterChurnModel",
        estimator=xgb_churn,
        model_data=step_train_churn.properties.ModelArtifacts.S3ModelArtifacts,
        content_types=["text/csv"],
        response_types=["text/csv"],
        inference_instances=["ml.m5.xlarge"],
        transform_instances=["ml.m5.xlarge"],
        model_package_group_name="BillingForecastModels",
        approval_status="Approved"
    )
    
    step_cond_churn = ConditionStep(
        name="CheckChurnModelPRAUC",
        conditions=[cond_lte],
        if_steps=[step_register_churn],
        else_steps=[]
    )
    
    pipeline = Pipeline(
        name=pipeline_name,
        parameters=[],
        steps=[step_train_churn, step_train_block, step_eval_churn, step_cond_churn]
    )
    
    return pipeline

if __name__ == "__main__":
    import json
    pipeline = get_pipeline("us-east-1", "arn:aws:iam::111122223333:role/DummyRole", "dummy-bucket")
    print(json.dumps(json.loads(pipeline.definition()), indent=2))
