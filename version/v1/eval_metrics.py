import json 
from deepeval.metrics import AnswerRelevancyMetric,FaithfulnessMetric,ContextualRelevancyMetric,GEval
from deepeval.test_case import LLMTestCase,SingleTurnParams
from deepeval.models import OllamaModel


""" 
we are going to evaluate Rag on four metrics
    * answer relevency- is my answer replying to the question
    * faithfulness- are answer based on the context
    * context relevency- are we getting right info about the question.
    * correctness- how correct the rag answer(expected) to the actual one.
"""

ollama_model = OllamaModel(
    model="llama3.1",
    base_url="http://localhost:11434",
    temperature=0
)

with open("result1.jsonl","r",encoding="utf-8") as file:
    results=[json.loads(line) for line in file]

evaluated_results=[]

for i,result in enumerate(results,start=1):
    print(f"\nEvaluating test {i}/{len(results)}")
    # print("Context:", repr(result["context"]))
    # print("Type:", type(result["context"]))

    test_case=LLMTestCase(
        input=result["question"],
        actual_output=result["actual_answer"],
        expected_output=result["expected_answer"],
        retrieval_context=result["context"]
    )

    answer_relevancy=AnswerRelevancyMetric(threshold=0.7,model=ollama_model)
    faithfulness=FaithfulnessMetric(threshold=0.7,model=ollama_model)
    context_relevency=ContextualRelevancyMetric(threshold=0.7,model=ollama_model)
    correctness=GEval(
        name="Correctness",
        criteria=(
            "Determine whether the actual output is factually correct based on the expect output"
        ),
        evaluation_params=[
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT
        ],
        model=ollama_model,
    )

    answer_relevancy.measure(test_case)
    faithfulness.measure(test_case)
    context_relevency.measure(test_case)
    correctness.measure(test_case)


    evaluated_result={
        **result,
        "answer_relevency":answer_relevancy.score,
        "faithfilness":faithfulness.score,
        "context_relevancy":context_relevency.score,
        "correctness":correctness.score
    }

    evaluated_results.append(evaluated_result)

    print("Answer Relevancy:",answer_relevancy.score)
    print("faithfullness:",faithfulness.score)
    print("context_relevancy:",context_relevency.score)
    print("correctness:",correctness.score)

with open("evaluated_result1.jsonl","w",encoding="utf-8") as file:
    for result in evaluated_results:
        file.write(json.dumps(result)+"\n")

print("Done result saved to evaluated_result1.jsonl")

