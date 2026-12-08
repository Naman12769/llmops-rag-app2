# from time import sleep

# from deepeval.dataset.dataset import EvaluationDataset
# from deepeval.test_case.llm_test_case import LLMTestCase
# from dotenv import load_dotenv
# from pathlib import Path
# from rag_workflow import graph

# # state=graph.invoke({"query":"What is the main topic of the transcript?"})
# # print(state.get("response"))
# # print(state.get("retrieved_docs"))
# # print(state['response'])
# # print(state['retrieved_docs'])


# # load the api key 

# ROOT_DIR=Path(__file__).parent
# GOLDENS_PATH=ROOT_DIR/"datasets"/"goldens"/"golden_dataset.json" 
# EVALUATION_DATASET_DIR=GOLDENS_PATH.parent.parent/"eval_dataset"

# EVALUATION_DATASET_DIR.mkdir(exist_ok=True,parents=True)  

# dataset=EvaluationDataset()

# dataset.add_goldens_from_json_file(file_path=GOLDENS_PATH) 


# for golden in dataset.goldens:
#   final_state=graph.invoke({"query":golden.input})
#   sleep(3)
#   test_case=LLMTestCase(
#     input=golden.input,
#     expected_output=golden.expected_output,
#     actual_output=final_state.get("response"),
#     retrieval_context=final_state["retrieved_docs"]
#   )
#   dataset.add_test_case(test_case=test_case)

# import json

# test_cases_data = [
#     {
#         "input": tc.input,
#         "actual_output": tc.actual_output,
#         "expected_output": tc.expected_output,
#         "retrieval_context": tc.retrieval_context
#     }
#     for tc in dataset.test_cases
# ]

# output_file = EVALUATION_DATASET_DIR / "evaluation_dataset.json"

# with open(output_file, "w", encoding="utf-8") as file:
#     json.dump(test_cases_data, file, indent=4, ensure_ascii=False)

# print("Test cases saved:", len(test_cases_data))


from deepeval.dataset.dataset import EvaluationDataset
from deepeval.test_case.llm_test_case import LLMTestCase
from dotenv import load_dotenv
from pathlib import Path 
from app.rag_workflow_new import graph
# import app.rag_workflow
from logging import getLogger,StreamHandler,Formatter,INFO

from config.config import params_config

# load evaluation dataset params
evaluation_dataset_params = params_config.evaluation_dataset
golden_dataset_params = params_config.golden_dataset

load_dotenv()

def generate_evaluation_dataset():

  ROOT_DIR=Path(__file__).resolve().parent.parent.parent 
  GOLDENS_PATH=(ROOT_DIR/"data"/"evaluation"/"goldens"/golden_dataset_params.golden_dataset_filename).with_suffix(".json")
  EVALUATION_DATA_DIR=ROOT_DIR/"data"/"evaluation"/"eval_dataset"
  EVALUATION_DATA_DIR.mkdir(exist_ok=True,parents=True)

  logger=getLogger(name="Dataset Logger")
  handler=StreamHandler()
  logger.addHandler(handler)
  logger.setLevel(INFO)
  formatter = Formatter(fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
  handler.setFormatter(fmt=formatter)


  golden_dataset=EvaluationDataset()
  golden_dataset.add_goldens_from_json_file(file_path=GOLDENS_PATH)

  eval_dataset=EvaluationDataset()

  for count,golden in enumerate(golden_dataset.goldens,1):
    final_state=graph.invoke({"query":golden.input})
    test_case=LLMTestCase(
      input=golden.input,
      actual_output=final_state.get("response"),
      expected_output=golden.expected_output,
      retrieval_context=[doc.page_content for doc in final_state.get("retrieved_docs")]
    )

    eval_dataset.add_test_case(test_case)
    logger.log(level=INFO, msg=f"Added test case no. {count}")

  eval_dataset.save_as(
    file_type="json",
    directory=EVALUATION_DATA_DIR,
    file_name=evaluation_dataset_params.evaluation_dataset_filename,
    include_test_cases=True
  )

if __name__=="__main__":
  generate_evaluation_dataset()