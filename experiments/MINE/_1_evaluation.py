from dotenv import load_dotenv
import dspy
from datasets import load_dataset
from kg_gen.steps._3_deduplicate import DeduplicateMethod
import numpy as np
import networkx as nx
from kg_gen.kg_gen import KGGen
import json
import sys
import os
import threading
import time
from typing import Literal
import typer
from concurrent.futures import ThreadPoolExecutor, as_completed

# Serializza le chiamate LLM verso la GPU: l'A16 con Qwen3-VL-8B gestisce
# efficientemente 1 richiesta alla volta; richieste concorrenti si accodano
# lato server e causano timeout.
LLM_SEMAPHORE = threading.Semaphore(1)
_llm_call_counter = 0
_llm_call_lock = threading.Lock()


def _next_llm_call_index() -> int:
    global _llm_call_counter
    with _llm_call_lock:
        _llm_call_counter += 1
        return _llm_call_counter


def _with_retry(fn, max_retries: int = 5, base_delay: float = 30.0):
    """Esegue fn con retry + backoff esponenziale in caso di eccezione."""
    for attempt in range(max_retries):
        try:
            return fn()
        except Exception as e:
            if attempt == max_retries - 1:
                raise
            delay = base_delay * (2 ** attempt)
            print(f"[RETRY {attempt + 1}/{max_retries}] {type(e).__name__}: {e}. Attendo {delay:.0f}s...")
            time.sleep(delay)

# Add the src directory to Python path to import from source code
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

load_dotenv()

# Configure DSPy with LLM from environment variables
lm = dspy.LM(
    model=os.getenv("LLM_MODEL", "openai/gpt-5"),
    api_key=os.getenv("LLM_API_KEY", os.getenv("OPENAI_API_KEY")),
    api_base=os.getenv("LLM_API_BASE"),
    temperature=float(os.getenv("LLM_TEMPERATURE", "1.0")),
    max_tokens=8000,
    timeout=1800,
)
dspy.configure(lm=lm)


# Define DSPy signature for evaluation
class EvaluateResponse(dspy.Signature):
    """Determine whether the context contains the information stated in the correct answer. Respond with 1 if yes, 0 if no."""

    context: str = dspy.InputField(desc="The context to evaluate")
    correct_answer: str = dspy.InputField(desc="The correct answer to check for")
    evaluation: int = dspy.OutputField(
        desc="1 if context contains the correct answer, 0 otherwise"
    )


# Create DSPy module for evaluation
class ResponseEvaluator(dspy.Module):
    def __init__(self):
        super().__init__()
        self.evaluate = dspy.ChainOfThought(EvaluateResponse)

    def forward(self, context, correct_answer):
        return self.evaluate(context=context, correct_answer=correct_answer)


def gpt_evaluate_response(correct_answer: str, context: str) -> int:
    def _call():
        with LLM_SEMAPHORE:
            idx = _next_llm_call_index()
            print(f"[LLM chiamata {idx}] evaluate_response")
            evaluator = ResponseEvaluator()
            result = evaluator.forward(context=context, correct_answer=correct_answer)
            return result.evaluation
    return _with_retry(_call)


def evaluate_accuracy(
    kggen: KGGen,
    queries: list[dict],
    node_embeddings: dict[str, np.ndarray],
    graph: nx.DiGraph,
    output_file: str,
):
    print(
        f"Graph has {graph.number_of_nodes()} nodes and {graph.number_of_edges()} edges."
    )
    correct = 0
    results = []
    i = 0
    for query in queries:
        print(f"Evaluating query {i + 1}/{len(queries)}: {query}")
        i += 1
        *_, context_text = kggen.retrieve(query, node_embeddings, graph)
        evaluation = gpt_evaluate_response(query, context_text)
        result = {
            "correct_answer": query,
            "retrieved_context": context_text,
            "evaluation": evaluation,
        }
        results.append(result)
        correct += evaluation

    accuracy = correct / len(queries)
    results.append({"accuracy": f"{accuracy * 100:.2f}%"})

    # Save results to file
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {output_file}")


def process_single_evaluation(
    i: int,
    data: dict | str,
    queries: list[dict],
    kggen: KGGen,
    evaluation_model: str,
    model_name: str,
    reasoning_effort: str | None,
    temperature: float,
    deduplication_method: Literal["semhash", "full"] | None = "full",
    no_dspy: bool = False,
) -> tuple[int, bool, str]:
    """Process a single evaluation task. Returns (index, success, message)."""
    print(f"[{i}] Starting evaluation...")

    # Build directory name based on evaluation model
    if evaluation_model == "local":
        # Build directory name from model config
        dir_name = model_name.replace("/", "-")
        if reasoning_effort:
            dir_name += f"-{reasoning_effort}"
        dir_name += f"-{temperature}"
        if deduplication_method:
            dir_name += f"-{deduplication_method}"
        if no_dspy:
            dir_name += "-no-dspy"
    else:
        # For pre-generated KGs from HuggingFace dataset
        dir_name = f"hf-{evaluation_model}"

    output_file = f"experiments/MINE/results/{dir_name}/results_{i}.json"
    if os.path.exists(output_file):
        print(f"[{i}] Output file already exists, skipping evaluation")
        return (i, True, f"Output file already exists at {output_file}")
    try:
        # Create the output directory if it doesn't exist
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        print(f"[{i}] Output directory created")

        if not deduplication_method:
            method = None
        else:
            method = (
                DeduplicateMethod.SEMHASH
                if deduplication_method == "semhash"
                else DeduplicateMethod.FULL
            )

        if evaluation_model == "local":
            # Generate the graph from text
            print(f"[{i}] Generating graph from text...")
            def _generate():
                with LLM_SEMAPHORE:
                    idx = _next_llm_call_index()
                    print(f"[LLM chiamata {idx}] kggen.generate [item {i}]")
                    return kggen.generate(data, deduplication_method=method, no_dspy=no_dspy)
            graph = _with_retry(_generate)
            print(f"[{i}] Graph generated successfully")
            kg_output_file = f"experiments/MINE/results/{dir_name}/kg_{i}.json"
            KGGen.export_graph(graph, kg_output_file)
            print(f"[{i}] Graph exported to {kg_output_file}")
        else:
            print(f"[{i}] Loading graph from dict...")
            graph = kggen.from_dict(data)

        print(f"[{i}] Converting to NetworkX...")
        nxGraph = kggen.to_nx(graph)
        print(f"[{i}] Generating embeddings...")
        node_embeddings, _ = kggen.generate_embeddings(nxGraph)
        print(f"[{i}] Evaluating accuracy...")
        evaluate_accuracy(
            kggen,
            queries,
            node_embeddings,
            nxGraph,
            output_file,
        )
        return (i, True, f"Successfully processed {output_file}")
    except Exception as e:
        print(f"[{i}] ERROR: {str(e)}")
        return (i, False, f"Error processing {output_file}: {str(e)}")


def main(
    model: str = None,
    api_key_env: str = "LLM_API_KEY",
    api_base_url: str = None,
    # local: means re-run the KG generation step
    # kggen: means use the KG generated and saved in the huggingface dataset, same for graphrag and openie
    evaluation_model: Literal["local", "kggen", "graphrag", "openie"] = "local",
    reasoning_effort: str = None,
    temperature: float = None,
    deduplication_method: Literal["semhash", "full"] | None = "semhash",
    no_dspy: bool = False,
    max_workers: int = 64,
):
    # Use environment variables as defaults
    if model is None:
        model = os.getenv("LLM_MODEL", "openai/gpt-5-nano")
    if api_base_url is None:
        api_base_url = os.getenv("LLM_API_BASE")
    if temperature is None:
        temperature = float(os.getenv("LLM_TEMPERATURE", "1.0"))
    print("model used: " + model)
    print("api_base_url_used: " + api_base_url)
    print(f"temperature used: {temperature}")
    # Load data from Hugging Face (with local fallback)
    dataset = load_dataset("josancamon/kg-gen-MINE-evaluation-dataset")["train"]
    queries = [item["generated_queries"] for item in dataset.to_list()]

    if evaluation_model == "local":
        kg_data = [item["essay_content"] for item in dataset.to_list()]
    elif evaluation_model == "kggen":
        kg_data = [item["kggen"] for item in dataset.to_list()]
    elif evaluation_model == "graphrag":
        kg_data = [item["graphrag_kg"] for item in dataset.to_list()]
    elif evaluation_model == "openie":
        kg_data = [item["openie_kg"] for item in dataset.to_list()]

    kggen = KGGen(
        retrieval_model="all-MiniLM-L6-v2",
        reasoning_effort=reasoning_effort,
        temperature=temperature,
        model=model,
        api_key=os.getenv(api_key_env),
        api_base=api_base_url,
        max_tokens=8000,
    )
    valid_pairs = [
        (kg, queries) for kg, queries in zip(kg_data, queries) if kg is not None
    ]

    print(f"Processing {len(valid_pairs)} evaluations with {max_workers} workers...")

    # Process evaluations in parallel using ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks
        futures = {
            executor.submit(
                process_single_evaluation,
                i,
                kg,
                queries,
                kggen,
                evaluation_model,
                model,
                reasoning_effort,
                temperature,
                deduplication_method,
                no_dspy,
            ): i
            for i, (kg, queries) in enumerate(valid_pairs)
        }

        # Process results as they complete
        completed = 0
        for future in as_completed(futures):
            completed += 1
            i, success, message = future.result()
            status = "✓" if success else "✗"
            print(f"[{completed}/{len(valid_pairs)}] {status} {message}")

    print(f"\nCompleted all {len(valid_pairs)} evaluations!")


if __name__ == "__main__":
    typer.run(main)
    # uv run experiments/MINE/_1_evaluation.py --model together_ai/openai/gpt-oss-20b --reasoning-effort low --deduplication-method semhash --max-workers 110 --api-base-url https://api.together.xyz/v1 --api-key-env TOGETHER_API_KEY
