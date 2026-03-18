import sys
from awsglue.utils import getResolvedOptions
from pyspark.context import SparkContext
from awsglue.context import GlueContext
from awsglue.job import Job
from sagemaker.feature_store.feature_group import FeatureGroup
from sagemaker.session import Session
import boto3

args = getResolvedOptions(sys.argv, ['JOB_NAME', 'SNOWFLAKE_SECRET', 'FEATURE_STORE_BUCKET'])

sc = SparkContext()
glueContext = GlueContext(sc)
spark = glueContext.spark_session
job = Job(glueContext)
job.init(args['JOB_NAME'], args)

# Snowflake connection details
sf_options = {
    "sfUrl": "your_account.snowflakecomputing.com",
    "sfUser": "glue_user",
    "sfPassword": args['SNOWFLAKE_SECRET'], # Usually retrieved from Secrets Manager
    "sfDatabase": "YOUR_DATABASE",
    "sfSchema": "ANALYTICS",
    "sfWarehouse": "COMPUTE_WH"
}

# 1. Read data from Snowflake ANALYTICS schema (Billing Docs, Customers, Accounting)
df_billing = spark.read.format("snowflake").options(**sf_options).option("dbtable", "VBRK_VBRP_FCT").load()
df_customer = spark.read.format("snowflake").options(**sf_options).option("dbtable", "DIM_CUSTOMER").load()
df_accounting = spark.read.format("snowflake").options(**sf_options).option("dbtable", "BSID_BSAD_FCT").load()

# 2. Compute Features
# In a real scenario, this involves complex aggregations using PySpark
# Example: computing billing frequency 3m/6m/12m, avg billing amount, payment delays, etc.
# For illustration, assuming df_features is the denormalized constructed DataFrame
df_features = df_customer.join(df_billing, "customer_id", "left") \
                         .join(df_accounting, "customer_id", "left")
# Adding an event_time column required for SageMaker Feature Store
from pyspark.sql.functions import current_timestamp
df_features = df_features.withColumn("billing_period_date", current_timestamp())

# 3. Write to SageMaker Feature Store
# Convert Spark DF to Pandas DF for SageMaker SDK ingestion (or use SageMaker Spark SDK)
# For large datasets, write to S3 as Parquet and ingest into offline store directly
pandas_df = df_features.toPandas()

# Initialize SageMaker session
boto_session = boto3.Session()
sagemaker_session = Session(boto_session=boto_session)

feature_group_name = "customer_billing_behavior"
feature_group = FeatureGroup(name=feature_group_name, sagemaker_session=sagemaker_session)

# Assuming feature group is already created via IaC or earlier setup, we ingest
feature_group.ingest(data_frame=pandas_df, max_workers=3, wait=True)

print("Feature engineering and ingestion completed.")
job.commit()
