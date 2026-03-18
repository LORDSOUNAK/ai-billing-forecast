from aws_cdk import (
    Stack,
    aws_sagemaker as sagemaker,
    aws_glue as glue,
    aws_lambda as _lambda,
    aws_apigateway as apigw,
    aws_events as events,
    aws_events_targets as targets,
    aws_iam as iam,
    aws_s3 as s3,
    Duration,
    RemovalPolicy,
)
from constructs import Construct

class BillingForecastingStack(Stack):

    def __init__(self, scope: Construct, construct_id: str, **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)

        # 1. S3 Buckets for Data and Model Artifacts
        data_bucket = s3.Bucket(self, "BillingForecastingData",
                                removal_policy=RemovalPolicy.RETAIN,
                                auto_delete_objects=False)

        model_bucket = s3.Bucket(self, "BillingForecastingModels",
                                 removal_policy=RemovalPolicy.RETAIN,
                                 auto_delete_objects=False)

        # 2. IAM Roles
        sagemaker_role = iam.Role(self, "SageMakerExecutionRole",
                                  assumed_by=iam.ServicePrincipal("sagemaker.amazonaws.com"),
                                  managed_policies=[
                                      iam.ManagedPolicy.from_aws_managed_policy_name("AmazonSageMakerFullAccess"),
                                      iam.ManagedPolicy.from_aws_managed_policy_name("AmazonS3FullAccess")
                                  ])

        glue_role = iam.Role(self, "GlueExecutionRole",
                             assumed_by=iam.ServicePrincipal("glue.amazonaws.com"),
                             managed_policies=[
                                 iam.ManagedPolicy.from_aws_managed_policy_name("service-role/AWSGlueServiceRole"),
                                 iam.ManagedPolicy.from_aws_managed_policy_name("AmazonS3FullAccess")
                             ])
        
        lambda_role = iam.Role(self, "LambdaBedrockExecutionRole",
                               assumed_by=iam.ServicePrincipal("lambda.amazonaws.com"),
                               managed_policies=[
                                   iam.ManagedPolicy.from_aws_managed_policy_name("service-role/AWSLambdaBasicExecutionRole")
                               ])
        
        # Grant Bedrock access to Lambda
        lambda_role.add_to_policy(iam.PolicyStatement(
            actions=["bedrock:InvokeModel"],
            resources=["*"]
        ))

        # 3. Glue Job for Feature Engineering
        feature_engineering_job = glue.CfnJob(self, "FeatureEngineeringJob",
                                              command=glue.CfnJob.JobCommandProperty(
                                                  name="glueetl",
                                                  python_version="3",
                                                  script_location=f"s3://{data_bucket.bucket_name}/scripts/feature_engineering.py"
                                              ),
                                              role=glue_role.role_arn,
                                              glue_version="4.0",
                                              worker_type="G.1X",
                                              number_of_workers=10,
                                              execution_property=glue.CfnJob.ExecutionPropertyProperty(
                                                  max_concurrent_runs=1
                                              ))

        # 4. SageMaker Pipeline (Logical construct, typically defined via Python SDK in pipeline script, 
        # but we can provision the SageMaker Project/Model Package Group here)
        model_package_group = sagemaker.CfnModelPackageGroup(self, "BillingForecastModelPackageGroup",
                                                             model_package_group_name="BillingForecastModels",
                                                             model_package_group_description="Registry for Churn, Block, and Revenue models")

        # 5. Lambda & API Gateway for GenAI What-If Query Layer
        query_orchestrator = _lambda.Function(self, "QueryOrchestrator",
                                              runtime=_lambda.Runtime.PYTHON_3_12,
                                              handler="query_orchestrator.lambda_handler",
                                              code=_lambda.Code.from_asset("genai"), # expects a local directory `genai`
                                              role=lambda_role,
                                              timeout=Duration.seconds(30),
                                              environment={
                                                  "SNOWFLAKE_ACCOUNT": "your_account_id",
                                                  "SNOWFLAKE_USER": "your_user",
                                                  "SNOWFLAKE_DATABASE": "your_database",
                                                  "SNOWFLAKE_SCHEMA": "PREDICTIONS"
                                              })

        api = apigw.LambdaRestApi(self, "WhatIfQueryApi",
                                  handler=query_orchestrator,
                                  proxy=True,
                                  rest_api_name="BillingForecastWhatIfService")

        # 6. EventBridge Schedule (monthly trigger)
        # e.g., triggering on the 3rd day of the month
        event_rule = events.Rule(self, "MonthlyPipelineTrigger",
                                 schedule=events.Schedule.cron(day="3", hour="0", minute="0"))
        
        # In a real setup, target would be the SageMaker Pipeline execution.
        # Here we mock it by targeting the Glue Job (Step 1) as entrypoint if pipeline not managed natively.
        # Alternatively, Lambda can trigger the SageMaker Pipeline.
