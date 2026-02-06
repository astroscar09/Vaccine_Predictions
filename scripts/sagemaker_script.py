from sagemaker.xgboost import XGBoost
import sagemaker
import boto3
import os

aws_region = os.environ.get('AWS_REGION', 'us-east-2')
os.environ['AWS_DEFAULT_REGION'] = aws_region

boto_session = boto3.Session(region_name=aws_region)
sess = sagemaker.Session(boto_session=boto_session)


bucket = os.environ.get('S3_BUCKET', 'h1n1-project')

s3_train_path = f"s3://{bucket}/raw_data/"  # folder containing both CSVs

role = os.environ['SAGEMAKER_ROLE']

xgb_estimator = XGBoost(
    entry_point="train.py",
    role=role,
    sagemaker_session=sess,
    instance_type="ml.m5.large",
    instance_count=1,
    source_dir = os.environ.get('SOURCE_DIR', '/home/ec2-user/Script/srcdir'),
    framework_version="1.7-1",
    output_path=f"s3://{bucket}/xgb-output",
    hyperparameters={
        "n_estimators": 300,
        "max_depth": 5,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "objective": "binary:logistic",
        "eval_metric": "logloss"
    }
)

xgb_estimator.fit({"train": s3_train_path})
