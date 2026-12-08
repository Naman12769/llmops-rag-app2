from data.generate_eval_dataset import generate_evaluation_dataset
from evals.application_evals.evaluate_rag_app import evaluate_app
from dotenv import load_dotenv
from config.config import params_config
from pathlib import Path
import json
from langfuse import get_client
from typing import Literal
import mlflow
import logging
from logging import INFO
import dagshub
import json
from utils.mlflow_utils import log_run_info,initialize_dagshub


load_dotenv()

ROOT_DIR=Path(__file__).parent.parent.parent

def flatten_params(params_dict:dict)->dict:
  config_dict={}
  for key,value in params_dict.items():
    if isinstance(value,dict):
      config_dict.update(flatten_params(value))
    else:
      if key in config_dict:
        raise ValueError(f"Duplicate key found:{key}")
      config_dict[key]=value
  return config_dict


def get_latest_results(dir_path: Path | str, pattern: str):
    if isinstance(dir_path, str):
        dir_path = Path(dir_path)
    
    if not dir_path.is_dir():
        raise ValueError("Provided path is not a directory")

    filenames = []
    
    files = dir_path.glob(pattern)
    for file in files:
        filenames.append(file.stem)
        
    return max(filenames)
  

def get_metrics_from_results(results_json)->dict:
  metrics={}
  with open(results_json,'r') as file:
    metrics_results=json.load(file)["metricsScores"]

    for result in metrics_results:
      metric_name=result['metric'].removesuffix("[GEval]") if "[GEval]" in result['metric'] else result['metric'].strip()
      scores=result['scores']
      avg_score=round(sum(scores)/len(scores),2)

      metrics[metric_name]=avg_score

  return metrics

def import_system_prompt(label="staging")->str:
  langfuse=get_client()
  prompt=langfuse.get_prompt(
    name="rag_app_system_prompt",
    type="text",
    label=label
  )

  return prompt.prompt

def artifact_name(artifact_type:Literal["eval_dataset","golden_dataset"],artifact_dir:str)->tuple[str,str]:
  DATA_PATH=ROOT_DIR/"data"/"evaluation"
  if artifact_type=="eval_dataset":
    artifact_path=(DATA_PATH/"eval_dataset"/params_config.evaluation_dataset.evaluation_dataset_filename).as_posix()+".json"
    return (artifact_path,artifact_dir)

  elif artifact_type=="golden_dataset":
    artifact_path=(DATA_PATH/"goldens"/params_config.golden_dataset.golden_dataset_filename).as_posix()+".json"
    return (artifact_path,artifact_dir)


def return_code_files():
  code_file_paths=ROOT_DIR/"src"
  app_code_path=code_file_paths/"app"/"rag_workflow_new.py"
  eval_data_path=code_file_paths/"data"/"generate_eval_dataset.py"
  golden_data_path=code_file_paths/"data"/"generate_goldens_new.py"
  evaluation_path=code_file_paths/"evals"/"application_evals"/"evaluate_rag_app.py"

  return [file.as_posix() for file in [app_code_path,eval_data_path,golden_data_path,evaluation_path]]

if __name__=="__main__":
  # initialize dagshub
  dagshub.init(repo_owner='Naman12769', repo_name='llmops-rag-app', mlflow=True)
  mlflow.set_tracking_uri("https://dagshub.com/Naman12769/llmops-rag-app.mlflow")
  # initialize_dagshub()
  mlflow.set_experiment("rag-app")

  logger=logging.getLogger(name="MLFLOW LOGGER")
  handler=logging.StreamHandler()
  logger.addHandler(handler)
  logger.setLevel(INFO)
  formatter = logging.Formatter(fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
  handler.setFormatter(fmt=formatter)

  # experiment_id = mlflow.get_experiment_by_name("rag-app").experiment_id
  # get all the params
  with mlflow.start_run() as run:
    all_params=params_config.model_dump()
    params_dict=flatten_params(all_params)
    mlflow.log_params(params_dict)

    logger.info("Parameters logged")

    # generate evaluation data
    generate_evaluation_dataset()
    logger.info("evaluation dataset created")
          
    #run the eval pipeline
    # evaluate_app()
    logger.info("evaluation complete")
          
    # paths for latest reports
    RESULT_DIR = ROOT_DIR / "reports" / "evaluation_results"
    REPORT_DIR = ROOT_DIR / "reports" / "evaluation_report"
          
    # get the latest files after eval pipeline
    latest_results_filename = get_latest_results(RESULT_DIR,"*.json")
    latest_report_filename = get_latest_results(REPORT_DIR,"*.md")

    results_file = (RESULT_DIR / latest_results_filename).with_suffix(".json").as_posix()
    report_file = (REPORT_DIR / latest_report_filename).with_suffix(".md").as_posix()
          
    # log the evaluation results
    mlflow.log_artifact(results_file, "results")
    mlflow.log_artifact(report_file, "reports")
    logger.info("Results and Report logged")
          
    # log the metrics
    metrics = get_metrics_from_results(results_file)
    mlflow.log_metrics(metrics)
    logger.info("Metrics Logged")
          
    # log the system prompt
    system_prompt = import_system_prompt(params_config.rag_app.prompt_label)
    mlflow.log_text(system_prompt,artifact_file="system_prompt.txt")
    logger.info("System prompt logged")
          
          
    # log the datasets
    eval_dataset_artifact = artifact_name(artifact_type="eval_dataset",
                                              artifact_dir="eval_dataset")
    golden_dataset_artifact = artifact_name(artifact_type="golden_dataset",
                                                  artifact_dir="golden_dataset")
    print(eval_dataset_artifact)
    print(golden_dataset_artifact)
    mlflow.log_artifact(eval_dataset_artifact[0], eval_dataset_artifact[1])
    mlflow.log_artifact(golden_dataset_artifact[0], golden_dataset_artifact[1])
    logger.info("logged evaluation and golden datasets")

    code_files=return_code_files()
    for file in code_files:
      mlflow.log_artifact(file,"code")
    logger.info("code files logging")

    mlflow.set_tag("phase","noise_threshold")
    # mlflow.set_tag("stage","baseline")
    mlflow.set_tag("stage","challenger")

  run_id=run.info.run_id
  run_name=run.info.run_name
  log_run_info(run_id,run_name)