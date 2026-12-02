import os
import json 
from deepeval.metrics import AnswerRelevancyMetric,FaithfulnessMetric,ContextualRelevancyMetric,GEval
from deepeval.test_case import LLMTestCase,SingleTurnParams
from deepeval.evaluate import CacheConfig,AsyncConfig
from deepeval import evaluate
from deepeval.models import OllamaModel,GeminiModel


# ollama_model = OllamaModel(
#     model="llama3.1",
#     base_url="http://localhost:11434",
#     temperature=0
# )
gemini_model=GeminiModel(
    model="gemini-3.5-flash-lite",
    api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0
)

with open("result1.jsonl","r",encoding="utf-8") as file:
    results=[json.loads(line) for line in file]

questions_tests=[]

for i,result in enumerate(results,start=1):
    print(f"\nEvaluating test {i}/{len(results)}")

    context=result["context"]

    if isinstance(context,str):
        retrieval_context=[context]
    else:
        retrieval_context=context

    test_case=LLMTestCase(
        input=result["question"],
        actual_output=result["actual_answer"],
        expected_output=result["expected_answer"],
        retrieval_context=retrieval_context
    )

    questions_tests.append(test_case)

answer_relevancy=AnswerRelevancyMetric(threshold=0.7,model=gemini_model)
faithfulness=FaithfulnessMetric(threshold=0.7,model=gemini_model)
context_relevency=ContextualRelevancyMetric(threshold=0.7,model=gemini_model)
correctness=GEval(
    name="Correctness",
    criteria=(
        "Determine whether the actual output is factually correct based on the expect output"
    ),
    evaluation_params=[
        SingleTurnParams.ACTUAL_OUTPUT,
        SingleTurnParams.EXPECTED_OUTPUT
    ],
    model=gemini_model,
    threshold=0.7
)

evaluation_results=evaluate(
    test_cases=questions_tests,
    metrics=[
        answer_relevancy,
        faithfulness,
        context_relevency,
        correctness
    ],
    async_config=AsyncConfig(
        run_async=False
    ),
    cache_config=CacheConfig(
        use_cache=False,
        write_cache=False
    )
)

evaluated_results=[]

for i,(orginal_result,test_result) in enumerate(
    zip(results,evaluation_results.test_results),start=1):
    answer_relevancy_score=None
    faithfulness_score=None
    context_relevency_score=None
    correctness_score=None

    print("\nMetrics:")

    for metric in test_result.metrics_data or []:
        metric_name=metric.name.strip().lower()

        if metric_name=="answer relevancy":
            answer_relevancy_score=metric.score
        elif metric_name=="faithfulness":
            faithfulness_score=metric.score
        elif metric_name=="contextual relevancy":
            context_relevency_score=metric.score
        elif metric_name.startswith("correctness"):
            correctness_score=metric.score

    evaluated_result={
        **orginal_result,
        "answer_relevency":answer_relevancy_score,
        "faithfulness":faithfulness_score,
        "context_relevancy":context_relevency_score,
        "correctness":correctness_score
    }

    evaluated_results.append(evaluated_result)

with open("evaluated_result1.jsonl","w",encoding="utf-8") as file:
    for result in evaluated_results:
        file.write(json.dumps(result,ensure_ascii=False)+"\n")

print("Done results saved to evaluated_result1.jsonl")


