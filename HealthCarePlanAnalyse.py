
# Databricks notebook source
# MAGIC %pip install faker

# COMMAND ----------

# MAGIC %pip install openai
# MAGIC %pip install anthropic  
# MAGIC %pip install streamlit
# MAGIC %pip install plotly
# MAGIC %pip install textstat

# COMMAND ----------

# MAGIC %pip install xgboost scikit-learn

# COMMAND ----------

# MAGIC %md
# MAGIC ## Randon Data Generation

# COMMAND ----------

# Optimized Healthcare ML Pipeline - Performance Enhanced

from faker import Faker
import random
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, udf, rand, desc, row_number, lit, datediff, current_date, 
    explode, array, sum as sum_col, when, expr, round as spark_round,
    avg, count, max as spark_max, min as spark_min, broadcast
)
from pyspark.sql.types import (
    FloatType, IntegerType, ArrayType, StringType, DateType, 
    StructType, StructField, DoubleType
)
from pyspark.sql.window import Window
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.classification import LogisticRegression
from pyspark.ml import Pipeline
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.sql.functions import broadcast
import pyspark.sql.functions as F
import math

# Initialize Spark with Databricks-compatible configurations
def get_spark_session():
    """Get existing Spark session (Databricks manages this)"""
    try:
        spark = SparkSession.getActiveSession()
        if spark is None:
            # Fallback for local development
            spark = SparkSession.builder \
                .appName("DatabricksHealthcareAnalytics") \
                .config("spark.sql.adaptive.enabled", "true") \
                .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
                .config("spark.sql.adaptive.skewJoin.enabled", "true") \
                .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer") \
                .config("spark.sql.execution.arrow.pyspark.enabled", "true") \
                .getOrCreate()
        return spark
    except Exception as e:
        print(f"Warning: Could not configure Spark optimizations: {e}")
        return SparkSession.getActiveSession() or SparkSession.builder.getOrCreate()


# Step 1- Synthetic Patient Dataset Creation
def create_synthetic_patient_data(spark, num_records=100000):
    print(f"Generating {num_records:,} synthetic patient records...")
    
    # Define all data structures
    specialties = ["Orthopedics", "ENT", "General Surgery", "Gynaecology", 
                  "Urology", "Ophthalmology", "Cardiology"]
    specialty_weights = [30, 15, 25, 10, 10, 5, 5]
    seasons = ["Spring", "Summer", "Autumn", "Winter"]
    
    # Data generation with batch processing
    fake = Faker()
    Faker.seed(42)
    random.seed(42)
    
    # Generate data in batches
    batch_size = 10000
    all_data = []
    
    for batch_start in range(0, num_records, batch_size):
        batch_end = min(batch_start + batch_size, num_records)
        batch_data = []
        
        for i in range(batch_start + 1, batch_end + 1):
            row = (
                i,  # patient_id
                random.randint(18, 90),  # age
                random.choices(["M", "F"], weights=[48, 52], k=1)[0],  # gender
                random.choices(specialties, weights=specialty_weights, k=1)[0],  # specialty
                round(random.uniform(0.05, 0.5), 2),  # cancel_risk 
                random.randint(1, 10),  # los (length of stay)
                random.randint(2000, 10000),  # cost_estimate
                random.choice(seasons)  # season
            )
            batch_data.append(row)
        
        all_data.extend(batch_data)
        if batch_end % 20000 == 0:
            print(f"Generated {batch_end:,} records...")
    
    # Define schema explicitly for better performance
    columns = [
        "patient_id", "age", "gender", "specialty", 
        "cancel_risk", "los", "cost_estimate", "season"
    ]
    
    # Create DataFrame
    df = spark.createDataFrame(all_data, columns)
    df = df.cache()
    
    return df




# COMMAND ----------

# MAGIC %md
# MAGIC ## Feature Engineering - Indexers, Encoders and Vector Assembler

# COMMAND ----------

# Step 2: Features
def create_optimized_feature_pipeline():
    print("Building feature engineering pipeline...")
    
    # String Indexing
    indexers = [
        StringIndexer(inputCol="gender", outputCol="gender_index", handleInvalid="keep"),
        StringIndexer(inputCol="specialty", outputCol="specialty_index", handleInvalid="keep"),
        StringIndexer(inputCol="season", outputCol="season_index", handleInvalid="keep")
    ]
    
    # One-Hot Encoding 
    encoders = [
        OneHotEncoder(inputCol="gender_index", outputCol="gender_ohe", dropLast=True),
        OneHotEncoder(inputCol="specialty_index", outputCol="specialty_ohe", dropLast=True),
        OneHotEncoder(inputCol="season_index", outputCol="season_ohe", dropLast=True)
    ]
    
    #  Feature assembly
    assembler = VectorAssembler(
        inputCols=["age", "los", "cost_estimate", "cancel_risk", 
                  "gender_ohe", "specialty_ohe", "season_ohe"],
        outputCol="features",
        handleInvalid="skip"  # Skip invalid values instead of failing
    )
    
    # Build pipeline with all stages
    pipeline = Pipeline(stages=indexers + encoders + [assembler])
    
    return pipeline

# COMMAND ----------

# MAGIC %md
# MAGIC ## Extracting additional Features

# COMMAND ----------

# Step 3: Priority Score Calculation
def calculate_priority_score_optimized(age, los, cost_estimate, cancel_risk, specialty, gender, season):
    """
    Priority score calculation with vectorized operations
    """
    score = 0.0
    
    #  Age factor
    score += 0.15 if age > 70 else 0.0
    
    #  LOS factor
    score += 0.15 if los > 3 else 0.0
    
    #  Cost factor
    score += 0.15 if cost_estimate > 5000 else 0.0
    
    # Pre-computed specialty Weight
    specialty_weights = {
        "Cardiology": 0.15, "General Surgery": 0.13, "Urology": 0.11,
        "Gynaecology": 0.09, "Ophthalmology": 0.07, "Orthopedics": 0.05, "ENT": 0.03
    }
    score += specialty_weights.get(specialty, 0.0)
    
    # season factor
    if season == "Winter":
        score += 0.07
    elif season == "Autumn":
        score += 0.03
    
    return min(score, 1.0)

# Register UDF
priority_score_udf = udf(calculate_priority_score_optimized, FloatType())

def add_priority_and_readmission_features(df):
    """
    Add priority score and readmission risk with SQL expressions
    Uses native Spark SQL for better performance than UDFs where possible
    """
    print("Computing priority scores and readmission risks...")
    
    # Add priority score using UDF 
    df_with_priority = df.withColumn("priority_score", priority_score_udf(
        col("age"), col("los"), col("cost_estimate"), col("cancel_risk"),
        col("specialty"), col("gender"), col("season")
    ))
    
    # Add readmission risk using SQL expression 
    df_with_features = df_with_priority.withColumn("readmit_risk",
        expr("""
            CASE 
                WHEN (
                    0.2 * (CASE WHEN age > 70 THEN 1 ELSE 0 END) +
                    0.2 * (CASE WHEN los > 5 THEN 1 ELSE 0 END) +
                    0.2 * cancel_risk +
                    0.2 * (CASE WHEN cost_estimate > 6000 THEN 1 ELSE 0 END) +
                    0.2 * (CASE WHEN season = 'Winter' THEN 1 ELSE 0 END)
                ) > 1.0 THEN 1.0
                ELSE (
                    0.2 * (CASE WHEN age > 70 THEN 1 ELSE 0 END) +
                    0.2 * (CASE WHEN los > 5 THEN 1 ELSE 0 END) +
                    0.2 * cancel_risk +
                    0.2 * (CASE WHEN cost_estimate > 6000 THEN 1 ELSE 0 END) +
                    0.2 * (CASE WHEN season = 'Winter' THEN 1 ELSE 0 END)
                )
            END
        """)
    )
    
    return df_with_features

# COMMAND ----------

# MAGIC %md
# MAGIC ## Hypertuning of Logistic Regression and XGBoost Model and comparision to find best model

# COMMAND ----------

# Additional imports needed
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
import xgboost as xgb
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
import numpy as np
import pandas as pd
import time

def train_optimized_ml_model(df_model):
   
    print("Training machine learning model with hypertuning and XGBoost comparison...")
    
    # Create binary label
    df_labeled = df_model.withColumn("label", 
        when(col("readmit_risk") > 0.5, 1).otherwise(0)
    )
    
    # train-test split
    train_df, test_df = df_labeled.randomSplit([0.8, 0.2], seed=42)
    
    # Cache training data for multiple iterations
    train_df = train_df.cache()
    
    print("Phase 1: Training Hypertuned Logistic Regression...")
    
    # LOGISTIC REGRESSION WITH HYPERPARAMETER TUNING
    lr = LogisticRegression(
        featuresCol="features", 
        labelCol="label", 
        predictionCol="prediction",
        rawPredictionCol="score_raw", 
        probabilityCol="probability",
        threshold=0.5
    )
    
    # Hyperparameter grid for Logistic Regression
    lr_paramGrid = ParamGridBuilder() \
        .addGrid(lr.regParam, [ 0.01, 0.1]) \
        .addGrid(lr.elasticNetParam, [ 0.5, 1.0]) \
        .addGrid(lr.maxIter, [ 50, 100]) \
        .build()
    
    # Set up cross-validation for Logistic Regression
    lr_evaluator = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="score_raw")
    
    lr_crossval = CrossValidator(
        estimator=lr,
        estimatorParamMaps=lr_paramGrid,
        evaluator=lr_evaluator,
        numFolds=3,
        seed=42
    )
    
    # Train Logistic Regression with hyperparameter
    lr_start_time = time.time()
    lr_cv_model = lr_crossval.fit(train_df)
    lr_best_model = lr_cv_model.bestModel
    lr_time = time.time() - lr_start_time
    
    # Generate LR predictions
    lr_predictions = lr_best_model.transform(df_labeled)
    
    # Extract probabilities for LR
    def extract_prob(probability_vector):
        """Extract probability for positive class (index 1)"""
        if probability_vector is not None:
            return float(probability_vector[1])
        return 0.0
    
    extract_prob_udf = udf(extract_prob, FloatType())
    
    lr_predictions = lr_predictions.withColumn("score", 
        extract_prob_udf(col("probability"))
    ).withColumn("percentage", 
        spark_round(extract_prob_udf(col("probability")) * 100, 2)
    )
    
    # Evaluate LR performance
    lr_auc = lr_evaluator.evaluate(lr_predictions)
    lr_accuracy_evaluator = MulticlassClassificationEvaluator(
        labelCol="label", predictionCol="prediction", metricName="accuracy"
    )
    lr_accuracy = lr_accuracy_evaluator.evaluate(lr_predictions)
    
    print(f"Hypertuned Logistic Regression completed in {lr_time:.2f}s")
    print(f"Best LR params: regParam={lr_best_model.getRegParam():.3f}, "
          f"elasticNet={lr_best_model.getElasticNetParam():.1f}, maxIter={lr_best_model.getMaxIter()}")
    print(f"LR Performance: AUC={lr_auc:.4f}, Accuracy={lr_accuracy:.4f}")
    
    print("\n Phase 2: Training XGBoost with hypertuning...")
    
    # === XGBOOST WITH HYPERPARAMETER TUNING ===
    
    # Convert Spark DataFrame to format compatible with XGBoost
    def vector_to_array(vector):
        return vector.toArray().tolist()
    
    vector_to_array_udf = udf(vector_to_array, ArrayType(DoubleType()))
    
    # Prepare data for XGBoost
    df_with_arrays = df_labeled.withColumn("features_array", vector_to_array_udf(col("features")))
    pandas_df = df_with_arrays.select("features_array", "label", "patient_id", 
                                     "age", "gender", "specialty", "cancel_risk", 
                                     "los", "cost_estimate", "season", "readmit_risk", 
                                     "priority_score").toPandas()
    
    # Prepare feature matrix for XGBoost
    X = np.array(pandas_df['features_array'].tolist())
    y = pandas_df['label'].values
    
    # Train-test split for XGBoost (same ratio as Spark)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # XGBoost hyperparameter grid (optimized for performance vs time)
    xgb_params = {
        'max_depth': [3, 4, 6],
        'learning_rate': [0.1, 0.2],
        'n_estimators': [50, 100],
        'subsample': [0.8, 1.0],
        'colsample_bytree': [0.8, 1.0]
    }
    
    # Create XGBoost classifier
    xgb_model = xgb.XGBClassifier(
        random_state=42,
        eval_metric='logloss',
        use_label_encoder=False,
        verbosity=0  # Reduce output noise
    )
    
    # Perform XGBoost hyperparameter tuning
    xgb_start_time = time.time()
    xgb_grid_search = GridSearchCV(
        estimator=xgb_model,
        param_grid=xgb_params,
        scoring='roc_auc',
        cv=3,
        n_jobs=-1,
        verbose=0
    )
    
    xgb_grid_search.fit(X_train, y_train)
    xgb_best_model = xgb_grid_search.best_estimator_
    xgb_time = time.time() - xgb_start_time
    
    # Generate XGBoost predictions for full dataset
    xgb_full_predictions = xgb_best_model.predict(X)
    xgb_full_probabilities = xgb_best_model.predict_proba(X)[:, 1]
    
    # Calculate XGBoost performance
    xgb_auc = roc_auc_score(y, xgb_full_probabilities)
    xgb_accuracy = accuracy_score(y, xgb_full_predictions)
    
    print(f"XGBoost completed in {xgb_time:.2f}s")
    print(f"Best XGB params: {xgb_grid_search.best_params_}")
    print(f"XGB Performance: AUC={xgb_auc:.4f}, Accuracy={xgb_accuracy:.4f}")
    

# COMMAND ----------

# MAGIC %md
# MAGIC ## Tuned XGBoost Model

# COMMAND ----------

# Step 4 - Train Optimized ML Model with XGBoost
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
import numpy as np
import pandas as pd
import time

# Add missing PySpark imports
from pyspark.sql.functions import col, when, lit, row_number
from pyspark.sql.types import ArrayType, DoubleType, IntegerType, StructType, StructField
from pyspark.sql.window import Window
from pyspark.sql import functions as F
from pyspark.ml.functions import vector_to_array
from pyspark.sql.functions import udf

def train_optimized_ml_model(df_model):
    """
    ML training using XGBoost with pre-tuned optimal parameters
    - Uses best performing parameters from hyperparameter tuning
    """
    print("Training XGBoost model with tuned parameters.")
    
    # Create binary label column
    df_labeled = df_model.withColumn("label", 
        when(col("readmit_risk") > 0.5, 1).otherwise(0)
    )
    
    # train-test split for XGBoost
    train_df, test_df = df_labeled.randomSplit([0.8, 0.2], seed=42)
    
    # Cache training data for multiple iterations
    train_df = train_df.cache()
    
    print("Training XGBoost with optimal parameters...")
    
    # XGBOOST WITH OPTIMAL PARAMETERS
    
    # Convert Spark DataFrame to format compatible with XGBoost
    def vector_to_array(vector):
        """Convert Spark ML Vector to Python list for XGBoost"""
        return vector.toArray().tolist()
    
    vector_to_array_udf = udf(vector_to_array, ArrayType(DoubleType()))
    
    # Prepare data for XGBoost
    df_with_arrays = df_labeled.withColumn("features_array", vector_to_array_udf(col("features")))
    pandas_df = df_with_arrays.select("features_array", "label", "patient_id", 
                                     "age", "gender", "specialty", "cancel_risk", 
                                     "los", "cost_estimate", "season", "readmit_risk", 
                                     "priority_score").toPandas()
    
    # Prepare feature matrix for XGBoost
    X = np.array(pandas_df['features_array'].tolist())
    y = pandas_df['label'].values
    
    print(f"Training on {len(X):,} samples with {X.shape[1]} features")
    
    # Create XGBoost classifier with optimal parameters
    xgb_model = xgb.XGBClassifier(
        max_depth=3,
        learning_rate=0.1,
        n_estimators=50,
        subsample=0.8,
        colsample_bytree=1.0,
        
        # Additional optimal settings
        random_state=42,
        eval_metric='logloss',
        use_label_encoder=False,
        verbosity=0  # Reduce output noise
    )
    
    # Train XGBoost model
    xgb_start_time = time.time()
    print("Training XGBoost model...")
    
    xgb_model.fit(X, y)
    xgb_time = time.time() - xgb_start_time
    
    # Generate XGBoost predictions for full dataset
    xgb_full_predictions = xgb_model.predict(X)
    xgb_full_probabilities = xgb_model.predict_proba(X)[:, 1]
    
    # Calculate XGBoost performance
    xgb_auc = roc_auc_score(y, xgb_full_probabilities)
    xgb_accuracy = accuracy_score(y, xgb_full_predictions)
    
    print(f"XGBoost completed in {xgb_time:.2f}s")
    print(f"XGB Performance: AUC={xgb_auc:.4f}, Accuracy={xgb_accuracy:.4f}")
    
    spark = df_model.sparkSession
    
    # Create results DataFrame
    print("Converting predictions to Spark DataFrame format...")
    
    # Add prediction columns to the original df_labeled DataFrame
    predictions = df_labeled.withColumn("prediction", lit(0).cast(IntegerType())) \
                           .withColumn("score", lit(0.0).cast(DoubleType())) \
                           .withColumn("percentage", lit(0.0).cast(DoubleType()))
    
    # Convert predictions to list for easier handling
    pred_list = [int(p) for p in xgb_full_predictions]
    score_list = [float(s) for s in xgb_full_probabilities]
    percentage_list = [round(float(s) * 100, 2) for s in xgb_full_probabilities]
    
    # Create a temporary DataFrame with just the predictions
    pred_data = [(i, pred_list[i], score_list[i], percentage_list[i]) 
                 for i in range(len(pred_list))]
    
    pred_schema = StructType([
        StructField("row_id", IntegerType(), False),
        StructField("prediction_val", IntegerType(), False),
        StructField("score_val", DoubleType(), False),
        StructField("percentage_val", DoubleType(), False)
    ])
    
    pred_df = spark.createDataFrame(pred_data, pred_schema)
    
    # Add row numbers to original DataFrame for joining
    window_spec = Window.orderBy(col("patient_id"))
    df_with_row_id = predictions.withColumn("row_id", row_number().over(window_spec) - 1)
    
    # Join predictions back to original data
    predictions = df_with_row_id.join(pred_df, "row_id") \
                               .withColumn("prediction", col("prediction_val")) \
                               .withColumn("score", col("score_val")) \
                               .withColumn("percentage", col("percentage_val")) \
                               .drop("row_id", "prediction_val", "score_val", "percentage_val")
    
    # Store XGBoost model in lr_model variable for compatibility with existing code
    lr_model = xgb_model
    
    # Final output (same format as original function)
    print(f"Model AUC: {xgb_auc:.3f}")
    print(f"Training time: {xgb_time:.2f} seconds")
    
    # Clean up cached data
    train_df.unpersist()
    
    # lr_model now contains the optimized XGBoost model
    return predictions, lr_model


# COMMAND ----------

# MAGIC %md
# MAGIC ## Anslysis Functions
# MAGIC - analyze_capacity_impact_optimized
# MAGIC - identify_high_risk_patients_optimized
# MAGIC - optimize_schedule_optimized

# COMMAND ----------

# Step 4: Capacity Analysis Functions
def analyze_capacity_impact_optimized(df_w, baseline_capacity=100, uplift_percentage=20):
    """
    Highly optimized capacity impact analysis
    - Reduced window operations
    - Efficient aggregations  
    """
    print(f"Analyzing capacity impact: {uplift_percentage}% uplift...")
    
    # Calculate new capacity
    new_capacity = int(baseline_capacity * (1 + uplift_percentage/100))
    
    # Get total patients count 
    total_patients = df_w.count()
    
    # indow specification 
    window_spec = Window.orderBy(desc("priority_score"), desc("wait_days"))
    
    # Add queue position with window function
    df_ordered = df_w.withColumn("queue_position", row_number().over(window_spec))
    
    # Calculate scheduling weeks using native SQL functions (faster than UDFs)
    df_scheduled = df_ordered.withColumn(
        "baseline_week", 
        F.ceil(col("queue_position") / lit(baseline_capacity))
    ).withColumn(
        "new_week", 
        F.ceil(col("queue_position") / lit(new_capacity))
    )
    
    # Calculate summary metrics efficiently using single pass aggregations
    summary_stats = df_scheduled.agg(
        F.max("baseline_week").alias("baseline_weeks_needed"),
        F.max("new_week").alias("new_weeks_needed"),
        F.count(when(col("new_week") < col("baseline_week"), 1)).alias("patients_moved_earlier"),
        F.avg(col("baseline_week") - col("new_week")).alias("avg_weeks_saved")
    ).collect()[0]
    
    baseline_weeks_needed = summary_stats["baseline_weeks_needed"]
    new_weeks_needed = summary_stats["new_weeks_needed"]
    weeks_saved = baseline_weeks_needed - new_weeks_needed
    patients_moved_earlier = summary_stats["patients_moved_earlier"]
    avg_weeks_saved = summary_stats["avg_weeks_saved"]
    
    # Create weekly backlog analysis more efficiently
    weekly_data = []
    for week in range(1, min(baseline_weeks_needed + 1, 52)):  # Limit to 52 weeks for performance
        baseline_backlog = df_scheduled.filter(col("baseline_week") > week).count()
        new_backlog = df_scheduled.filter(col("new_week") > week).count()
        weekly_data.append((week, baseline_backlog, new_backlog))
    
    # Create result DataFrames with optimized schemas
    spark = df_w.sparkSession
    
    summary_schema = StructType([
        StructField("total_patients", IntegerType(), False),
        StructField("baseline_capacity", IntegerType(), False),
        StructField("new_capacity", IntegerType(), False),
        StructField("baseline_weeks", IntegerType(), False),
        StructField("new_weeks", IntegerType(), False),
        StructField("weeks_saved", IntegerType(), False),
        StructField("patients_moved_earlier", IntegerType(), False),
        StructField("avg_weeks_saved", DoubleType(), False)
    ])
    
    summary_data = [(
        total_patients, baseline_capacity, new_capacity,
        baseline_weeks_needed, new_weeks_needed, weeks_saved,
        patients_moved_earlier, avg_weeks_saved or 0.0
    )]
    
    summary_df = spark.createDataFrame(summary_data, summary_schema)
    
    # Create weekly DataFrame
    weekly_schema = StructType([
        StructField("week", IntegerType(), False),
        StructField("baseline_backlog", IntegerType(), False),
        StructField("new_backlog", IntegerType(), False)
    ])
    
    weekly_df = spark.createDataFrame(weekly_data, weekly_schema)
    
    return summary_df, weekly_df, df_scheduled

def identify_high_risk_patients_optimized(df, risk_threshold=0.7):
    """
    Optimized high-risk patient identification with efficient filtering
    """
    print(f"Identifying high-risk patients (threshold: {risk_threshold})...")
    
    high_risk_df = df.filter(col("readmit_risk") > risk_threshold) \
                     .orderBy(desc("readmit_risk")) \
                     .cache()  # Cache since this might be used multiple times
    
    # Get count efficiently
    high_risk_count = high_risk_df.count()
    print(f"Found {high_risk_count:,} high-risk patients")
    
    return high_risk_df

def optimize_schedule_optimized(df, weekly_capacity=100, risk_weight=0.3):
    """
    Optimized scheduling with efficient score calculation
    Uses native Spark operations for better performance
    """
    print("Creating optimized schedule...")
    
    # Calculate combined score using native Spark functions (faster than UDF)
    df_with_combined = df.withColumn(
        "combined_score", 
        (col("priority_score") * lit(1 - risk_weight)) + (col("readmit_risk") * lit(risk_weight))
    )
    
    # Efficient window operation with optimized ordering
    window_spec = Window.orderBy(desc("combined_score"), desc("wait_days"))
    
    # Schedule patients efficiently
    df_scheduled = df_with_combined.withColumn(
        "queue_position", row_number().over(window_spec)
    ).withColumn(
        "scheduled_week", F.ceil(col("queue_position") / lit(weekly_capacity))
    )
    
    return df_scheduled



# COMMAND ----------

# MAGIC %md
# MAGIC - generate_wait_days_optimized

# COMMAND ----------

# Step 6: Optimized Wait Days Generation
def generate_wait_days_optimized(predictions):
    
    """
    Optimized wait days generation function
    """
    print("Generating wait days...")
    
    # Generate wait days 
    df_w = predictions.withColumn(
        "wait_days",
        (100 - (col("priority_score") * 100)).cast(IntegerType()) + 
        spark_round(rand(seed=42) * 30).cast(IntegerType())
    )
    
    return df_w



# COMMAND ----------

# MAGIC %md
# MAGIC # Main Pipeline Execution

# COMMAND ----------

# Step 7: Main Execution Pipeline with Performance Monitoring
def run_databricks_healthcare_pipeline():
    """
    Execute the complete Databricks-compatible healthcare analytics pipeline
    """
    import time
    
    print("Starting Databricks Healthcare Analytics Pipeline")
    print("=" * 60)
    
    start_time = time.time()
    
    # Get existing Spark session
    spark = get_spark_session()
    print(f"Using Spark session: {spark.version}")
    
    try:
        # Step 1: Generate synthetic data
        step_start = time.time()
        df = create_synthetic_patient_data(spark, num_records=100000)
        print(f"Step 1 completed in {time.time() - step_start:.2f}s")
        
        # Save to Delta table with optimized write
        step_start = time.time()
        
        # Step 2: Feature engineering
        step_start = time.time()
        pipeline = create_optimized_feature_pipeline()
        model = pipeline.fit(df)
        df_final = model.transform(df)
        print(f"Feature engineering completed in {time.time() - step_start:.2f}s")
        
        # Step 3: Add priority and readmission features
        step_start = time.time()
        df_model = add_priority_and_readmission_features(df_final)
        print(f"Priority/readmission features added in {time.time() - step_start:.2f}s")
        
        # Step 4: Train ML model
        step_start = time.time()
        predictions, lr_model = train_optimized_ml_model(df_model)
        print(f"ML model training completed in {time.time() - step_start:.2f}s")
        
        # Step 5: Generate wait days
        step_start = time.time()
        df_w = generate_wait_days_optimized(predictions)
        print(f"Wait days generated in {time.time() - step_start:.2f}s")
        
        # Write to a Delta Table
        df_w.write.format("delta") \
          .mode("overwrite") \
          .option("overwriteSchema", "true") \
          .saveAsTable("patient_data")
        print(f"Data saved to Delta table in {time.time() - step_start:.2f}s")

        # Step 6: Capacity analysis
        step_start = time.time()
        summary_df, weekly_df, df_scheduled = analyze_capacity_impact_optimized(
            df_w, baseline_capacity=100, uplift_percentage=20
        )
        #print(f"Capacity analysis completed in {time.time() - step_start:.2f}s")
        
        # # Step 7: Additional analyses
        step_start = time.time()
        high_risk_patients = identify_high_risk_patients_optimized(df_w, risk_threshold=0.7)
        # optimized_schedule = optimize_schedule_optimized(df_w, weekly_capacity=100, risk_weight=0.3)
        # print(f"Additional analyses completed in {time.time() - step_start:.2f}s")
        
        # # Display results
        # print("\n" + "="*60)
        # print("PIPELINE RESULTS")
        # print("="*60)
        
        # print("\n Capacity Analysis Summary:")
        # summary_df.show()
        
        print(f"\n High-Risk Patients: {high_risk_patients.count():,}")
        
        # print(f"\n Total Pipeline Execution Time: {time.time() - start_time:.2f}s")
        # print("="*60)
        
        # Return key objects for further analysis
        return {
            'df_final': df_w,
            'predictions': predictions,
            'ml_model': lr_model,
            # 'summary_df': summary_df,
            # 'weekly_df': weekly_df,
            'high_risk_patients': high_risk_patients,
            # 'optimized_schedule': optimized_schedule
        }
        
    except Exception as e:
        print(f" WARNING: Pipeline failed with error: {str(e)}")
        raise
    finally:
        try:
            spark.catalog.clearCache()
        except:
            pass  

# COMMAND ----------

# MAGIC %md
# MAGIC ## Calling Main Pipeline Function

# COMMAND ----------

# # Example usage
# if __name__ == "__main__":
#     # Run the Databricks-compatible pipeline
#     results = run_databricks_healthcare_pipeline()
#     print("\n Pipeline completed successfully!")
#     for key in results.keys():
#         print(f"  - {key}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## GENERATIVE AI QUERY SYSTEM

# COMMAND ----------

# MAGIC %md
# MAGIC - Import Libraries

# COMMAND ----------

#Import Libraries
import re
import json
from typing import Dict, List, Tuple, Any
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import col, avg, sum as spark_sum, count, when, round as spark_round
import openai  # or anthropic for Claude
from dataclasses import dataclass

# COMMAND ----------

@dataclass
class QueryResult:
    """Structure for query results"""
    query_type: str
    sql_query: str = None
    function_name: str = None
    parameters: Dict = None
    result_data: Any = None
    visualization_type: str = None
    cost_impact: float = None
    bed_days_freed: int = None

# COMMAND ----------

class HealthcareAIQueryProcessor:
    def __init__(self, spark_session: SparkSession, openai_api_key: str = None):
        self.spark = spark_session
        self.openai_api_key = openai_api_key
        if openai_api_key:
            openai.api_key = openai_api_key

        # Define available functions and their descriptions
        self.available_functions = {
            'analyze_capacity_impact_optimized': {
                'description': 'Analyze impact of capacity increase on waiting list',
                'parameters': ['baseline_capacity', 'uplift_percentage'],
                'returns': 'weeks_saved, patients_moved_earlier, cost_impact'
            },
            'identify_high_risk_patients_optimized': {
                'description': 'Find patients with high readmission risk',
                'parameters': ['risk_threshold'],
                'returns': 'high_risk_patient_count, potential_cost_savings'
            },
            'optimize_schedule_optimized': {
                'description': 'Create optimized schedule balancing priority and risk',
                'parameters': ['weekly_capacity', 'risk_weight'],
                'returns': 'optimized_schedule, efficiency_gain'
            },
            'simulate_cancellation_reduction': {
                'description': 'Simulate impact of reducing cancellations',
                'parameters': ['reduction_percentage'],
                'returns': 'cost_savings, bed_days_freed, capacity_freed'
            }
        }
        
        # Define common query patterns
        self.query_patterns = {
            'average_wait_time': r'(average|avg|mean).*(wait|waiting).*(time|days|period)',
            'capacity_analysis': r'(capacity|increase|uplift|boost).*((\d+)%?|\d+)',
            'cancellation_reduction': r'(reduce|decrease|lower).*(cancel|cancellation).*((\d+)%?|\d+)',
            'high_risk_patients': r'(high.risk|risky|dangerous).*(patient|case)',
            'specialty_analysis': r'(specialty|department|ward|category).*(analysis|breakdown|summary)',
            'cost_impact': r'(cost|expense|budget|saving).*(impact|effect|analysis)',
            'seasonal_readmission': r'(season|seasonal|winter|summer|spring|autumn).*(readmission|readmit)',
            'seasonal_cost': r'(season|seasonal|winter|summer|spring|autumn).*(cost|expense|budget)',
            'seasonal_analysis': r'(season|seasonal|winter|summer|spring|autumn).*(analysis|impact|effect|comparison)',
            'seasonal_comparison': r'(which|what).*(season|seasonal).*(highest|most|best|worst)',
            'age_based_risk': r'(risk|readmit|readmission).*(age|elderly|young|adult|child|children|senior|group|segment)|(age|elderly|young|adult|child|children|senior|group|segment).*(risk|readmit|readmission)',
            'age_based_cancellation': r'(age|elderly|young|children|child|senior|middle-aged|group|segment).*(cancel|cancellation)',
            'age_based_cost': r'(age|elderly|young|child|children|senior|middle-aged|group|segment).*(cost|expense|budget)'
        }
        
    def classify_query(self, user_query: str) -> str:
        """Classify the type of query based on patterns"""
        user_query_lower = user_query.lower()
        
        for query_type, pattern in self.query_patterns.items():
            if re.search(pattern, user_query_lower):
                return query_type
        
        return 'general_analysis'
    
    def extract_parameters(self, user_query: str) -> Dict:
        """Extract numerical parameters from user query"""
        parameters = {}
        
        # Extract percentages
        percent_match = re.search(r'(\d+(?:\.\d+)?)%?', user_query)
        if percent_match:
            parameters['percentage'] = float(percent_match.group(1))
        
        # Extract specific numbers
        number_matches = re.findall(r'\b(\d+(?:\.\d+)?)\b', user_query)
        if number_matches:
            parameters['numbers'] = [float(n) for n in number_matches]
        
        # Extract capacity numbers
        capacity_match = re.search(r'capacity.*?(\d+)', user_query.lower())
        if capacity_match:
            parameters['baseline_capacity'] = int(capacity_match.group(1))
            parameters['weekly_capacity'] = int(capacity_match.group(1))
    
        # Extract risk weight (for optimize schedule queries)
        risk_weight_match = re.search(r'risk.weight.*?(\d+(?:\.\d+)?)', user_query.lower())
        if risk_weight_match:
            parameters['risk_weight'] = float(risk_weight_match.group(1))
    
        # Extract threshold values
        threshold_match = re.search(r'threshold.*?(\d+(?:\.\d+)?)', user_query.lower())
        if threshold_match:
            parameters['threshold'] = float(threshold_match.group(1))
        
        # Extract specialties
        specialties = ["orthopedics", "ent", "general surgery", "gynaecology", 
                      "urology", "ophthalmology", "cardiology"]
        
        found_specialties = []
        for specialty in specialties:
            pattern = r'\b' + re.escape(specialty.lower()) + r'\b'
            if re.findall(pattern, user_query.lower()):
                found_specialties.append(specialty)
        
    
        # Store multiple specialties if found
        if found_specialties:
            titled_specialties = [s.title() for s in found_specialties]
            parameters['specialties'] = titled_specialties

        # Extract specific age (e.g., "age 65", "aged 50")
        age_match = re.search(r'\bage(?:d)?\s*(\d{1,3})\b', user_query.lower())
        if age_match:
            parameters['age'] = int(age_match.group(1))

        # Extract age range (e.g., "between 40 and 60")
        age_range_match = re.search(r'between\s+(\d{1,3})\s+(?:and|to)\s+(\d{1,3})', user_query.lower())
        if age_range_match:
            parameters['age_min'] = int(age_range_match.group(1))
            parameters['age_max'] = int(age_range_match.group(2))

        # Extract age groups
        age_groups = {
            "child": (0, 17),
            "young": (18, 35),
            "young adult": (18, 35),
            "adult": (36, 60),
            "elderly": (61, 120),
            "senior": (61, 120),
            "middle-aged": (40, 60),
        }

        for group in age_groups:
            if re.search(r'\b' + re.escape(group) + r'\b', user_query.lower()):
                parameters['age_group'] = group
                parameters['age_min'], parameters['age_max'] = age_groups[group]

        # for specialty in specialties:
        #     if specialty.lower() in user_query.lower():
        #         parameters['specialty'] = specialty.title()
        #         break
        
        return parameters
    
    def generate_sql_query(self, query_type: str, parameters: Dict) -> str:
        """Generate SQL query based on classification and parameters"""
        
        if query_type == 'average_wait_time':
            if 'specialties' in parameters and len(parameters['specialties']) > 0:
                specialty_list = "'" + "', '".join(parameters['specialties']) + "'"
                return f"""
                SELECT specialty, AVG(wait_days) as avg_wait_days, COUNT(*) as patient_count
                FROM patient_data 
                WHERE specialty IN ({specialty_list})
                GROUP BY specialty
                """
            else:
                return """
                SELECT specialty, AVG(wait_days) as avg_wait_days, COUNT(*) as patient_count
                FROM patient_data 
                GROUP BY specialty
                ORDER BY avg_wait_days DESC
                """
        
        elif query_type == 'specialty_analysis':
            if 'specialties' in parameters and len(parameters['specialties']) > 0:
                specialty_list = "'" + "', '".join(parameters['specialties']) + "'"
                return """
                SELECT 
                    specialty,
                    COUNT(*) as patient_count,
                    AVG(wait_days) as avg_wait_days,
                    AVG(cost_estimate) as avg_cost,
                    AVG(cancel_risk) as avg_cancel_risk,
                    AVG(readmit_risk) as avg_readmit_risk
                FROM patient_data
                WHERE specialty IN ({specialty_list}) 
                GROUP BY specialty
                ORDER BY patient_count DESC
                """
            else:
                return """
                SELECT 
                    specialty,
                    COUNT(*) as patient_count,
                    AVG(wait_days) as avg_wait_days,
                    AVG(cost_estimate) as avg_cost,
                    AVG(cancel_risk) as avg_cancel_risk,
                    AVG(readmit_risk) as avg_readmit_risk
                FROM patient_data 
                GROUP BY specialty
                ORDER BY patient_count DESC
                """
        
        elif query_type == 'high_risk_patients':
            threshold = parameters.get('percentage', 70) / 100
            if 'specialties' in parameters and len(parameters['specialties']) > 0:
                specialty_list = "'" + "', '".join(parameters['specialties']) + "'"
                return f"""
                SELECT 
                    specialty,
                    COUNT(*) as high_risk_count,
                    AVG(readmit_risk) as avg_risk,
                    AVG(cost_estimate) as avg_cost
                FROM patient_data 
                WHERE readmit_risk > {threshold}
                AND specialty IN    ({specialty_list}) 
                GROUP BY specialty
                ORDER BY high_risk_count DESC
                """
            else:
                return f"""
                SELECT 
                    specialty,
                    COUNT(*) as high_risk_count,
                    AVG(readmit_risk) as avg_risk,
                    AVG(cost_estimate) as avg_cost
                FROM patient_data 
                WHERE readmit_risk > {threshold}
                GROUP BY specialty
                ORDER BY high_risk_count DESC
                """
        
        elif query_type == 'cost_impact':
            if 'specialties' in parameters and len(parameters['specialties']) > 0:
                specialty_list = "'" + "', '".join(parameters['specialties']) + "'"
                return f"""
                SELECT 
                    specialty,
                    SUM(cost_estimate) as total_cost,
                    AVG(cost_estimate) as avg_cost,
                    COUNT(*) as patient_count,
                    SUM(cost_estimate * cancel_risk) as potential_loss_from_cancellations
                FROM patient_data
                WHERE specialty IN ({specialty_list}) 
                GROUP BY specialty
                ORDER BY total_cost DESC
                """
            else:
                return """
                SELECT 
                    specialty,
                    SUM(cost_estimate) as total_cost,
                    AVG(cost_estimate) as avg_cost,
                    COUNT(*) as patient_count,
                    SUM(cost_estimate * cancel_risk) as potential_loss_from_cancellations
                FROM patient_data 
                GROUP BY specialty
                ORDER BY total_cost DESC
                """
        elif query_type == 'seasonal_analysis':
            if 'specialties' in parameters and len(parameters['specialties']) > 0:
                specialty_list = "'" + "', '".join(parameters['specialties']) + "'"
                return f"""
                SELECT season, 
                    AVG(cancel_risk) AS avg_cancel_risk,
                    COUNT(*) AS total_cases
                FROM patient_data
                WHERE specialty IN ({specialty_list})
                GROUP BY season
                ORDER BY avg_cancel_risk DESC
                """
            else:
                return f"""
                SELECT season, 
                    AVG(cancel_risk) AS avg_cancel_risk,
                    COUNT(*) AS total_cases
                FROM patient_data
                GROUP BY season
                ORDER BY avg_cancel_risk DESC
                """
        elif query_type == 'age_based_risk':
            age_filter = self.build_age_filter(parameters)
            where_clause = f"WHERE {age_filter}" if age_filter else ""
            return f"""
            SELECT
            CASE 
                    WHEN age BETWEEN 0 AND 17 THEN 'Child'
                    WHEN age BETWEEN 18 AND 35 THEN 'Young Adult'
                    WHEN age BETWEEN 36 AND 60 THEN 'Adult'
                    WHEN age > 60 THEN 'Elderly'
                    ELSE 'Unknown'
                    END AS age_group, 
            AVG(readmit_risk) AS avg_readmit_risk,
            COUNT(*) AS total_patients
            FROM patient_data
            {where_clause}
            GROUP BY age_group
            """
                
        elif query_type == 'age_based_cancellation':
            age_filter = self.build_age_filter(parameters)
            where_clause = f"WHERE {age_filter}" if age_filter else ""
            return f"""
                SELECT 
                    CASE 
                    WHEN age BETWEEN 0 AND 17 THEN 'Child'
                    WHEN age BETWEEN 18 AND 35 THEN 'Young Adult'
                    WHEN age BETWEEN 36 AND 60 THEN 'Adult'
                    WHEN age > 60 THEN 'Elderly'
                    ELSE 'Unknown'
                    END AS age_group,
                    AVG(cancel_risk) AS avg_cancel_risk,
                    COUNT(*) AS total_patients
                FROM patient_data
                {where_clause}
                GROUP BY age_group
                ORDER BY avg_cancel_risk DESC
                """
        elif query_type == 'age_based_cost':
            age_filter = self.build_age_filter(parameters)
            where_clause = f"WHERE {age_filter}" if age_filter else ""
            return f"""
                SELECT 
                    CASE 
                    WHEN age BETWEEN 0 AND 17 THEN 'Child'
                    WHEN age BETWEEN 18 AND 35 THEN 'Young Adult'
                    WHEN age BETWEEN 36 AND 60 THEN 'Adult'
                    WHEN age > 60 THEN 'Elderly'
                    ELSE 'Unknown'
                    END AS age_group,
                    AVG(cost_estimate) AS avg_cost,
                    SUM(cost_estimate) AS total_cost,
                    COUNT(*) AS patient_count
                FROM patient_data
                {where_clause}
                GROUP BY age_group
                ORDER BY avg_cost DESC
                """

        
        return "SELECT * FROM patient_data LIMIT 10"  # Default query
    
    def simulate_cancellation_reduction(self, df: DataFrame, reduction_percentage: float) -> Dict:
        """Simulate the impact of reducing cancellations"""
        
        # Calculate current cancellation impact
        total_patients = df.count()
        current_cancellations = df.agg(spark_sum(col("cancel_risk"))).collect()[0][0]
        avg_cost = df.agg(avg(col("cost_estimate"))).collect()[0][0]
        avg_los = df.agg(avg(col("los"))).collect()[0][0]
        
        # Calculate reduction impact
        cancellations_prevented = current_cancellations * (reduction_percentage / 100)
        cost_savings = cancellations_prevented * avg_cost
        bed_days_freed = cancellations_prevented * avg_los
        
        # Calculate capacity freed (assuming 5 days per week operation)
        weekly_capacity_freed = bed_days_freed / 7 * 5
        
        return {
            'current_expected_cancellations': round(current_cancellations, 2),
            'cancellations_prevented': round(cancellations_prevented, 2),
            'cost_savings': round(cost_savings, 2),
            'bed_days_freed': round(bed_days_freed, 2),
            'weekly_capacity_freed': round(weekly_capacity_freed, 2),
            'reduction_percentage': reduction_percentage
        }
    
    def build_age_filter(self, parameters: Dict) -> str:
        """Build SQL WHERE clause for age filtering based on parameters"""
        age_conditions = []
        
        # Check for specific age
        if 'age' in parameters:
            age_conditions.append(f"age = {parameters['age']}")
        
        # Check for age range
        elif 'age_min' in parameters and 'age_max' in parameters:
            age_conditions.append(f"age BETWEEN {parameters['age_min']} AND {parameters['age_max']}")
        
        # Check for age group
        elif 'age_group' in parameters:
            group = parameters['age_group']
            if group == "child":
                age_conditions.append("age BETWEEN 0 AND 17")
            elif group in ["young", "young adult"]:
                age_conditions.append("age BETWEEN 18 AND 35")
            elif group == "adult":
                age_conditions.append("age BETWEEN 36 AND 60")
            elif group in ["elderly", "senior"]:
                age_conditions.append("age > 60")
            elif group == "middle-aged":
                age_conditions.append("age BETWEEN 40 AND 60")
        # If specialties are also specified, add specialty filter
        if 'specialties' in parameters and len(parameters['specialties']) > 0:
            specialty_list = "'" + "', '".join(parameters['specialties']) + "'"
            age_conditions.append(f"specialty IN ({specialty_list})")
        
        return " AND ".join(age_conditions) if age_conditions else ""
    
    def execute_function_call(self, function_name: str, parameters: Dict, df: DataFrame) -> Dict:
        """Execute specific function calls based on the query"""
        
        if function_name == 'simulate_cancellation_reduction':
            reduction_pct = parameters.get('percentage', 20)
            return self.simulate_cancellation_reduction(df, reduction_pct)
        
        elif function_name == 'analyze_capacity_impact_optimized':
            from your_existing_code import analyze_capacity_impact_optimized  # Import your existing function
            baseline_cap = parameters.get('baseline_capacity', 100)
            uplift_pct = parameters.get('percentage', 20)
            summary_df, weekly_df, scheduled_df = analyze_capacity_impact_optimized(df, baseline_cap, uplift_pct)
            
            # Extract key metrics
            summary_data = summary_df.collect()[0]
            return {
                'weeks_saved': summary_data['weeks_saved'],
                'patients_moved_earlier': summary_data['patients_moved_earlier'],
                'baseline_weeks': summary_data['baseline_weeks'],
                'new_weeks': summary_data['new_weeks'],
                'capacity_increase': f"{uplift_pct}%"
            }
        
        elif function_name == 'identify_high_risk_patients_optimized':
            threshold = parameters.get('percentage', 70) / 100
            high_risk_count = df.filter(col("readmit_risk") > threshold).count()
            avg_cost_high_risk = df.filter(col("readmit_risk") > threshold).agg(avg("cost_estimate")).collect()[0][0]
            
            return {
                'high_risk_patient_count': high_risk_count,
                'risk_threshold': threshold,
                'avg_cost_high_risk': round(avg_cost_high_risk, 2),
                'potential_intervention_needed': high_risk_count > 0
            }
        
        return {}
    
    def process_natural_language_query(self, user_query: str, df: DataFrame) -> QueryResult:
        """Main method to process natural language queries"""
        
        # Step 1: Classify the query
        query_type = self.classify_query(user_query)
        
        # Step 2: Extract parameters
        parameters = self.extract_parameters(user_query)
        
        # Step 3: Determine if it's a SQL query or function call
        result = QueryResult(query_type=query_type)
        
        if query_type in ['cancellation_reduction', 'capacity_analysis']:
            # Function call approach
            if 'cancel' in user_query.lower():
                result.function_name = 'simulate_cancellation_reduction'
            elif 'capacity' in user_query.lower() or 'increase' in user_query.lower():
                result.function_name = 'analyze_capacity_impact_optimized'
            elif query_type == 'high_risk_analysis':
                result.function_name = 'identify_high_risk_patients_optimized'
            elif query_type == 'schedule_optimization':
                result.function_name = 'optimize_schedule_optimized'
            
        if result.function_name:
            result.parameters = parameters
            result.result_data = self.execute_function_call(result.function_name, parameters, df)
            
        else:
            # SQL query approach
            result.sql_query = self.generate_sql_query(query_type, parameters)
            result.result_data = self.spark.sql(result.sql_query).toPandas()
        
        return result
    
    def format_response(self, result: QueryResult) -> str:
        """Format the response in a user-friendly way"""
        
        if result.function_name == 'simulate_cancellation_reduction':
            data = result.result_data
            return f"""
            **Cancellation Reduction Analysis**
            
            By reducing cancellations by {data['reduction_percentage']}%:
            • **Cost Savings**: £{data['cost_savings']:,.2f}
            • **Bed Days Freed**: {data['bed_days_freed']:.0f} days
            • **Weekly Capacity Freed**: {data['weekly_capacity_freed']:.1f} procedures
            • **Cancellations Prevented**: {data['cancellations_prevented']:.0f} cases
            
            This represents significant operational improvement and cost efficiency.
            """
        
        elif result.function_name == 'analyze_capacity_impact_optimized':
            data = result.result_data
            return f"""
            **Capacity Impact Analysis**
            
            With {data['capacity_increase']} capacity increase:
            • **Time Saved**: {data['weeks_saved']} weeks to clear backlog
            • **Patients Benefiting**: {data['patients_moved_earlier']} moved to earlier slots
            • **Original Timeline**: {data['baseline_weeks']} weeks
            • **New Timeline**: {data['new_weeks']} weeks
            
            This capacity boost significantly improves patient flow.
            """
        
        elif result.sql_query:
            # Format SQL query results
            if len(result.result_data) > 0:
                return f"**Query Results**: Found {len(result.result_data)} records\n\n" + \
                       result.result_data.to_string(index=False)
            else:
                return "No results found for your query."
        
        return "Query processed successfully."

# COMMAND ----------


# Example usage and testing
def main():
    """Example usage of the Healthcare AI Query System"""
    
    # Initialize Spark session (assuming you have one)
    spark = SparkSession.getActiveSession()

    # Step 1: Run your pipeline to get results
    print("Running pipeline...")
    results = run_databricks_healthcare_pipeline()

    # Step 2: Get your data
    df_main = results['df_final']

    # Step 3: Initialize the query processor  
    processor = HealthcareAIQueryProcessor(spark_session=spark, openai_api_key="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")

    print("Ready to test queries!")
    print("=" * 50)

    # COMMAND ----------

    # Step 4: Test some queries
    test_queries = [
    "What is the average wait time for Cardiology and Orthopedics?",
    "Show me high risk patients for cardiology", 
    "Reduce cancellations by 15%",
    "What is the cost impact for Orthopedics?",
    "Show specialty analysis breakdown",
    "What is the seasonal impact",
    "What is the readmission rate for elderly patients?",
    "What is the average cost for young adults?"
    ]

    for i, query in enumerate(test_queries, 1):
        print(f"\n Test {i}: '{query}'")
        print("-" * 40)
    
        try:
            # Process the query
            result = processor.process_natural_language_query(query, df_main)
        
        # Show what type it detected
            print(f"Query Type: {result.query_type}")
        
        # Show the result
            response = processor.format_response(result)
            print(response)
        
        except Exception as e:
            print(f"Error: {e}")
    
        print("\n" + "="*50)

    print("Testing complete!")

    # Optional: Test your own custom query
    custom_query = "Show me average wait time for Orthopedics"  # Change this to whatever you want

    print(f"\n Custom Query Test: '{custom_query}'")
    print("-" * 50)

    try:
        result = processor.process_natural_language_query(custom_query, df_main)
        print(f"Detected as: {result.query_type}")
        response = processor.format_response(result)
        print(response)
    except Exception as e:
        print(f"Error: {e}")

# COMMAND ----------

if __name__ == "__main__":
    main()

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT specialty,
# MAGIC        COUNT(*) / (MAX(wait_days)/7.0) AS estimated_weekly_patients
# MAGIC FROM patient_data
# MAGIC WHERE specialty = 'Orthopedics'
# MAGIC GROUP BY specialty
# MAGIC
# MAGIC               

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT 
# MAGIC     CASE 
# MAGIC         WHEN age < 18 THEN 'Child'
# MAGIC         WHEN age BETWEEN 18 AND 35 THEN 'Young Adult'
# MAGIC         WHEN age BETWEEN 36 AND 60 THEN 'Adult'
# MAGIC         ELSE 'Elderly'
# MAGIC     END AS age_group,
# MAGIC     COUNT(*) AS total_patients,
# MAGIC     AVG(readmit_risk) AS avg_readmit_risk,
# MAGIC     AVG(cancel_risk) AS avg_cancel_risk,
# MAGIC     AVG(cost_estimate) AS avg_cost,
# MAGIC     AVG(LOS) AS avg_los
# MAGIC FROM patient_data
# MAGIC GROUP BY age_group

# COMMAND ----------

# def test_healthcare_ai_query_processor(results):
#     """
#     Test the HealthcareAIQueryProcessor with various queries
#     using the results from the main pipeline
#     """
#     print("🧪 Testing Healthcare AI Query Processor")
#     print("=" * 60)
    
#     # Get Spark session
#     spark = get_spark_session()
    
#     # Initialize the AI Query Processor
#     processor = HealthcareAIQueryProcessor(spark_session=spark)
    
#     # Get the main dataframe from results
#     df_main = results['df_final']  # This contains all the processed data
    
#     # Test queries - mix of different types
#     test_queries = [
#         "What is the average wait time by specialty?",
#         "Show me high risk patients with readmission risk above 70%",
#         "Analyze specialty breakdown and summary",
#         "Reduce cancellations by 25%",
#         "Increase capacity by 30%",
#         "What is the cost impact by specialty?",
#         "Show readmission analysis for Orthopedics",
#         "Find patients with high readmission risk",
#         "Analyze cost savings if we reduce cancellations by 15%",
#         "What happens if we boost capacity by 20%?"
#     ]
    
#     print(f"🔍 Testing {len(test_queries)} different queries...")
#     print()
    
#     # Process each query
#     for i, query in enumerate(test_queries, 1):
#         print(f"📝 Query {i}: '{query}'")
#         print("-" * 50)
        
#         try:
#             # Process the query
#             result = processor.process_natural_language_query(query, df_main)
            
#             # Display classification info
#             print(f"🏷️  Query Type: {result.query_type}")
#             if result.function_name:
#                 print(f"🔧 Function: {result.function_name}")
#                 print(f"⚙️  Parameters: {result.parameters}")
#             elif result.sql_query:
#                 print(f"💾 SQL Query Generated:")
#                 print(f"   {result.sql_query.strip()}")
            
#             # Format and display response
#             formatted_response = processor.format_response(result)
#             print()
#             print("📊 **RESULT:**")
#             print(formatted_response)
            
#         except Exception as e:
#             print(f"❌ Error processing query: {str(e)}")
#             print(f"   Query: {query}")
        
#         print("\n" + "="*60 + "\n")
    
#     return processor