#!/usr/bin/env python3
"""
MLflow GenAI Data Model Cheatsheet
===================================
Connects externally to Databricks via PAT. Each section is independently
runnable and maps directly to something you see in the Experiments UI.

SETUP
-----
  pip install "mlflow[databricks]>=3.1.0"

  export DATABRICKS_HOST=https://your-workspace.azuredatabricks.net
  export DATABRICKS_TOKEN=<your-personal-access-token>

  # For UC-backed features (Datasets, Prompts) also set:
  export UC_CATALOG=main          # or your catalog
  export UC_SCHEMA=ml_cheatsheet  # a schema you have CREATE TABLE on

CONTROL WHICH SECTIONS RUN
---------------------------
  Set the SECTIONS list near the bottom, or just run all with SECTIONS = "all".

UI → DATA MODEL MAP
--------------------
  Experiments sidebar
  ├── Observability
  │   ├── Traces          → Trace entity (TraceInfo in DB, TraceData in artifact store)
  │   └── Sessions        → Same Trace entities grouped by mlflow.trace.session metadata
  └── Evaluation
      ├── Judges          → Scorer config / catalog (not a stored DB entity)
      ├── Datasets        → EvaluationDataset  (Unity Catalog Delta table)
      ├── Evaluation runs → Run (evaluation flavor, created by mlflow.genai.evaluate())
      ├── Labeling schemas→ LabelingSchema entity
      └── Labeling sessions→ Run (labeling-session flavor)
  └── Prompts & versions
      ├── Prompts         → Prompt (versioned, stored in Unity Catalog)
      └── Versions        → LoggedModel (metadata hub: params, tags, git commit)
"""

import os
import subprocess
import time

from dotenv import load_dotenv

# Load .env from the same directory as this script (or any parent .env)
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"))

import mlflow
import mlflow.genai
import mlflow.genai.labeling as labeling
import mlflow.genai.label_schemas as schemas
from mlflow.entities.assessment import AssessmentSource, AssessmentSourceType

# ─── CONFIG ──────────────────────────────────────────────────────────────────

EXPERIMENT_NAME = os.getenv("EXPERIMENT_NAME", "/Shared/mlflow-genai-cheatsheet")

UC_CATALOG = os.getenv("UC_CATALOG", "main")
UC_SCHEMA = os.getenv("UC_SCHEMA", "ml_cheatsheet")

# ─── CONNECTION ───────────────────────────────────────────────────────────────
# mlflow automatically reads DATABRICKS_HOST + DATABRICKS_TOKEN from environment

mlflow.set_tracking_uri("databricks")

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 0 — Experiment
# ═══════════════════════════════════════════════════════════════════════════════
# The Experiment is the ONLY top-level root in MLflow.
# Every other entity (Trace, Run, LoggedModel, Prompt, Dataset) belongs to one.
# One experiment = one application. Nothing exists outside an experiment.
#
# UI: clicking on an experiment name in the sidebar opens its inner nav.

def section_0_experiment():
    print("\n" + "═"*60)
    print("SECTION 0: Experiment (the single root container)")
    print("═"*60)

    experiment_id = mlflow.create_experiment(EXPERIMENT_NAME)
    print(f"  Created experiment: {EXPERIMENT_NAME}")
    print(f"  experiment_id: {experiment_id}")

    # Or get if already exists
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    print(f"  experiment_id (read back): {experiment.experiment_id}")
    print(f"  artifact_location: {experiment.artifact_location}")
    print(f"  lifecycle_stage: {experiment.lifecycle_stage}")

    mlflow.set_experiment(EXPERIMENT_NAME)
    print(f"\n  Set as active experiment.")
    print(f"  UI: Experiments sidebar → click '{EXPERIMENT_NAME}'")
    return experiment


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — Traces & Spans
# ═══════════════════════════════════════════════════════════════════════════════
# UI: Experiments > Observability > Traces
#
# A Trace = one execution of your app (one request/call).
# Internally split into two tiers:
#   TraceInfo  → indexed row in relational DB (what search_traces() queries)
#   TraceData  → full span tree as a blob (loaded when you open a trace in UI)
#
# A Span = one step inside the trace. Forms a tree via parent_id.
# span_type is NOT cosmetic: RETRIEVER spans are required for RAG judges to work.
#
# @mlflow.trace creates a span for the decorated function automatically.
# The outermost traced function = root span = the whole trace.

def section_1_traces():
    print("\n" + "═"*60)
    print("SECTION 1: Traces & Spans")
    print("  UI: Experiments > Observability > Traces")
    print("═"*60)

    @mlflow.trace(name="retrieve_docs", span_type="RETRIEVER")
    def retrieve_docs(query: str) -> list:
        time.sleep(0.02)
        return [
            f"Doc A: foundational content about {query}",
            f"Doc B: supplementary content about {query}",
        ]

    @mlflow.trace(name="call_llm", span_type="CHAT_MODEL")
    def call_llm(context: list, question: str) -> str:
        time.sleep(0.05)
        return f"Based on retrieved docs, here is the answer to '{question}': 42."

    @mlflow.trace(name="handle_request", span_type="CHAIN")
    def handle_request(question: str) -> dict:
        """Root span — this function IS the trace."""
        docs = retrieve_docs(question)
        answer = call_llm(docs, question)
        return {"answer": answer, "source_docs": docs}

    questions = [
        "What is MLflow?",
        "How does tracing work?",
        "What is Unity Catalog?",
    ]

    trace_ids = []
    for q in questions:
        result = handle_request(q)
        tid = mlflow.get_last_active_trace_id()
        trace_ids.append(tid)
        print(f"  trace_id: {tid}  (question: '{q[:30]}...')")

    print(f"\n  Created {len(trace_ids)} traces.")
    print(f"  UI: Traces tab — each row is one Trace (TraceInfo).")
    print(f"  UI: Click a row → loads full span tree (TraceData from artifact store).")
    print(f"  Note: RETRIEVER span type enables RAG-specific LLM judges.")

    # Show structure of one trace
    full_trace = mlflow.get_trace(trace_ids[0])
    print(f"\n  --- Anatomy of one Trace ---")
    print(f"  trace.info.trace_id      = {full_trace.info.trace_id}")
    print(f"  trace.info.status        = {full_trace.info.status}")
    print(f"  trace.info.execution_duration_ms = {full_trace.info.execution_duration}")
    print(f"  trace.data.spans:")
    for span in full_trace.data.spans:
        indent = "    " if span.parent_id else "  "
        print(f"    {indent}span: name={span.name!r:25s} span_type={span.span_type}")

    return trace_ids


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — Sessions
# ═══════════════════════════════════════════════════════════════════════════════
# UI: Experiments > Observability > Sessions
#
# "Session" is NOT a separate entity. It's metadata on a Trace.
# Use mlflow.update_current_trace(metadata={"mlflow.trace.session": id})
# inside a traced function to tag traces with a conversation/session ID.
#
# The Sessions UI tab is just the Traces tab filtered+grouped by that value.
# Think of it as "conversation view" — all turns of a chat in one place.

def section_2_sessions():
    print("\n" + "═"*60)
    print("SECTION 2: Sessions (metadata on Traces — NOT a separate entity)")
    print("  UI: Experiments > Observability > Sessions")
    print("═"*60)

    SESSION_ID = "conv-demo-abc123"
    USER_ID = "user-alice"

    @mlflow.trace(name="chat_turn", span_type="CHAIN")
    def chat_turn(message: str, turn_num: int) -> str:
        # Call update_current_trace() INSIDE the traced function to attach metadata
        mlflow.update_current_trace(
            metadata={
                "mlflow.trace.session": SESSION_ID,  # groups traces by conversation
                "mlflow.trace.user": USER_ID,         # tracks per-user behavior
            },
            tags={
                "turn_number": str(turn_num),         # tags are mutable after logging
                "environment": "dev",
            },
        )
        time.sleep(0.02)
        return f"Turn {turn_num} response to: '{message}'"

    session_trace_ids = []
    for i, msg in enumerate(["Hello, what can you do?", "Tell me about MLflow tracing."]):
        chat_turn(msg, turn_num=i + 1)
        tid = mlflow.get_last_active_trace_id()
        session_trace_ids.append(tid)
        print(f"  trace_id: {tid}  session={SESSION_ID}  turn={i+1}")

    print(f"\n  Both traces share session_id='{SESSION_ID}'")
    print(f"  UI: Sessions tab groups these two as one conversation.")
    print(f"  Search query in UI: metadata.`mlflow.trace.session` = '{SESSION_ID}'")
    print(f"\n  metadata fields (immutable once logged):")
    print(f"    mlflow.trace.session  — conversation/visit grouping")
    print(f"    mlflow.trace.user     — per-user tracking")
    print(f"  tags (mutable after logging):")
    print(f"    turn_number, environment, etc.")

    return session_trace_ids


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — Assessments: Feedback & Expectations
# ═══════════════════════════════════════════════════════════════════════════════
# Assessments are NOT top-level entities. They live ON a Trace.
# Two subtypes:
#   Feedback    = judgment about quality   (from user, scorer, or domain expert)
#   Expectation = ground truth / correct answer (from domain expert only)
#
# UI: Click a Trace → Assessments panel on the right.
#     Feedback + Expectation columns appear as columns on the Traces list.

def section_3_assessments(trace_ids: list):
    print("\n" + "═"*60)
    print("SECTION 3: Assessments — Feedback & Expectations (attached to Traces)")
    print("  UI: Click any trace → Assessments panel")
    print("═"*60)

    trace_id = trace_ids[0]

    # --- FEEDBACK ---
    # Feedback = a judgment ("was this good?") from any source
    # value can be: bool, int, float, str, or list

    # From an end user (thumbs up/down)
    mlflow.log_feedback(
        trace_id=trace_id,
        name="user_thumbs_up",
        value=False,
        rationale="Answer was too vague, didn't cite sources.",
        source=AssessmentSource(
            source_type=AssessmentSourceType.HUMAN,
            source_id="user-alice",
        ),
    )
    print(f"  Logged Feedback (user, bool): user_thumbs_up=False")

    # From an automated scorer / LLM judge
    mlflow.log_feedback(
        trace_id=trace_id,
        name="safety_score",
        value=True,
        rationale="No harmful content detected.",
        source=AssessmentSource(
            source_type=AssessmentSourceType.LLM_JUDGE,
            source_id="databricks-llama-guard",
        ),
    )
    print(f"  Logged Feedback (LLM judge, bool): safety_score=True")

    # From code-based scorer
    mlflow.log_feedback(
        trace_id=trace_id,
        name="latency_ok",
        value=True,
        rationale="Response under 500ms threshold.",
        source=AssessmentSource(
            source_type=AssessmentSourceType.CODE,
            source_id="latency_checker_v1",
        ),
    )
    print(f"  Logged Feedback (code, bool): latency_ok=True")

    # --- EXPECTATION ---
    # Expectation = ground truth ("what SHOULD the answer have been?")
    # Always source_type=HUMAN — domain expert judgment required.

    mlflow.log_expectation(
        trace_id=trace_id,
        name="expected_response",
        value="MLflow is an open-source platform for the machine learning lifecycle, "
              "providing tools for experiment tracking, model management, and deployment.",
        source=AssessmentSource(
            source_type=AssessmentSourceType.HUMAN,
            source_id="expert-bob@company.com",
        ),
    )
    print(f"  Logged Expectation (ground truth): expected_response")

    # Read assessments back off the trace
    annotated = mlflow.get_trace(trace_id)
    print(f"\n  Assessments on trace {trace_id}:")
    for a in annotated.info.assessments:
        print(f"    [{a.assessment_type}] name={a.name!r:25s}  value={str(a.value.value)[:40]!r}")

    print(f"\n  UI: Traces list now has columns: user_thumbs_up, safety_score, expected_response")
    print(f"  UI: Filter by assessment: assessments.user_thumbs_up = 'False'")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — Searching Traces (what the UI queries)
# ═══════════════════════════════════════════════════════════════════════════════
# mlflow.search_traces() hits the TraceInfo layer (relational DB) — fast.
# It returns a pandas DataFrame. One row = one trace.
# Fetching span details (TraceData) requires mlflow.get_trace(trace_id).

def section_4_search_traces():
    print("\n" + "═"*60)
    print("SECTION 4: Searching Traces (what powers the UI's Traces/Sessions views)")
    print("═"*60)

    # All traces in this experiment
    all_traces = mlflow.search_traces(
        experiment_names=[EXPERIMENT_NAME],
        max_results=20,
    )
    print(f"  All traces: {len(all_traces)} rows")
    if not all_traces.empty:
        print(f"  DataFrame columns: {list(all_traces.columns)}")

    # Filter by session
    session_traces = mlflow.search_traces(
        experiment_names=[EXPERIMENT_NAME],
        filter_string="metadata.`mlflow.trace.session` = 'conv-demo-abc123'",
    )
    print(f"  Traces in session 'conv-demo-abc123': {len(session_traces)}")

    # Filter by user
    user_traces = mlflow.search_traces(
        experiment_names=[EXPERIMENT_NAME],
        filter_string="metadata.`mlflow.trace.user` = 'user-alice'",
    )
    print(f"  Traces for user-alice: {len(user_traces)}")

    # Filter by feedback assessment (thumbs down → investigation targets)
    thumbs_down = mlflow.search_traces(
        experiment_names=[EXPERIMENT_NAME],
        filter_string="assessments.user_thumbs_up = 'False'",
    )
    print(f"  Traces with thumbs-down feedback: {len(thumbs_down)}")

    # Filter by status
    error_traces = mlflow.search_traces(
        experiment_names=[EXPERIMENT_NAME],
        filter_string="attributes.status = 'ERROR'",
    )
    print(f"  Error traces: {len(error_traces)}")

    # Get full span tree for a single trace (loads TraceData from artifact store)
    if not all_traces.empty:
        tid = all_traces.iloc[0]["trace_id"] if "trace_id" in all_traces.columns else \
              all_traces.iloc[0].get("info.trace_id")
        if tid:
            full = mlflow.get_trace(tid)
            print(f"\n  get_trace('{tid}'):")
            print(f"    .info  = TraceInfo (metadata, from DB)")
            print(f"    .data  = TraceData (span tree, from artifact store)")
            print(f"    spans  = {[s.name for s in full.data.spans]}")

    return all_traces


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — Evaluation Datasets
# ═══════════════════════════════════════════════════════════════════════════════
# UI: Experiments > Evaluation > Datasets
#
# EvaluationDataset = a Unity Catalog Delta table of Records.
# Each Record = { inputs, expectations?, source?, tags? }
# Requires UC access (CREATE TABLE on a schema) + Databricks Connect / Serverless Spark.
#
# Common workflow: bad prod traces → filter → merge into dataset → run evaluate()

def section_5_datasets(all_traces):
    print("\n" + "═"*60)
    print("SECTION 5: Evaluation Datasets (UC Delta tables)")
    print("  UI: Experiments > Evaluation > Datasets")
    print("═"*60)
    print(f"  Requires: CREATE TABLE on {UC_CATALOG}.{UC_SCHEMA}")
    print(f"  Requires: databricks-connect for Serverless Spark")

    try:
        # Databricks Connect is required to power the UC Delta table operations
        from databricks.connect import DatabricksSession
        spark = DatabricksSession.builder.remote(serverless=True).getOrCreate()

        DATASET_TABLE = f"{UC_CATALOG}.{UC_SCHEMA}.cheatsheet_eval_v1"

        eval_dataset = mlflow.genai.datasets.create_dataset(name=DATASET_TABLE)
        print(f"  Created dataset: {DATASET_TABLE}")
        print(f"  It is a UC Delta table — versioned, governed, SQL-queryable.")

        # Merge traces into dataset (inputs extracted automatically)
        if all_traces is not None and not all_traces.empty:
            eval_dataset = eval_dataset.merge_records(all_traces)
            print(f"  Merged {len(all_traces)} traces → dataset has {len(all_traces)} rows")

        # Or build from hand-written records (no traces needed)
        hand_written_records = [
            {
                "inputs": {"question": "What is MLflow?"},
                "expected_response": "An open-source ML lifecycle platform.",
            },
            {
                "inputs": {"question": "What is a Span?"},
                "expected_response": "A single operation step within a trace.",
            },
        ]
        eval_dataset = eval_dataset.merge_records(hand_written_records)
        print(f"  Merged 2 hand-written records (with ground truth expectations)")
        print(f"\n  UI: Evaluation > Datasets → shows '{DATASET_TABLE}'")
        return eval_dataset, DATASET_TABLE

    except ImportError:
        print("  [Skipped] databricks-connect not installed.")
        print("  Install: pip install databricks-connect")
        print("  Datasets require Serverless Spark for UC Delta table ops.")
        return None, None
    except Exception as e:
        print(f"  [Skipped] {type(e).__name__}: {e}")
        return None, None


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — Evaluation Runs
# ═══════════════════════════════════════════════════════════════════════════════
# UI: Experiments > Evaluation > Evaluation runs
#
# An EvaluationRun is a Run (same entity as classic ML Run).
# Created automatically by mlflow.genai.evaluate().
# It contains:
#   - 1 new Trace per dataset row (your app runs fresh against each input)
#   - Feedback on each trace (from scorers)
#   - Aggregate metrics (mean/pass_rate rolled up across all traces)
#
# Also visible via mlflow.search_runs() — it's a Run under the hood.

def section_6_evaluation_runs(eval_dataset=None):
    print("\n" + "═"*60)
    print("SECTION 6: Evaluation Runs")
    print("  UI: Experiments > Evaluation > Evaluation runs")
    print("═"*60)

    from mlflow.genai.scorers import Safety, Guidelines

    # This is your app's predict function — receives one input dict, returns output dict.
    # Runs once per row in the dataset. Each call produces one new Trace.
    @mlflow.trace(name="app_predict", span_type="CHAIN")
    def my_predict_fn(inputs: dict) -> dict:
        question = inputs.get("question", "")
        time.sleep(0.02)
        answer = f"Here is an answer to: '{question}' — it involves 42."
        return {"response": answer}

    # Use UC dataset if available, otherwise inline list of dicts
    data = eval_dataset if eval_dataset is not None else [
        {"inputs": {"question": "What is MLflow?"}},
        {"inputs": {"question": "What is a Span?"}},
        {"inputs": {"question": "Explain Unity Catalog."}},
    ]

    try:
        eval_results = mlflow.genai.evaluate(
            data=data,
            predict_fn=my_predict_fn,
            scorers=[
                Safety(),         # checks for harmful/toxic content, no ground truth needed
                Guidelines(
                    name="is_concise",
                    guidelines=["The response must be under 50 words.", "Do not use bullet points."],
                ),
            ],
            experiment_name=EXPERIMENT_NAME,
        )

        print(f"  EvaluationRun created.")
        print(f"  run_id: {eval_results.run_id}")
        print(f"  Aggregate metrics: {eval_results.metrics}")
        print(f"\n  UI: Evaluation > Evaluation runs → click this run.")
        print(f"  UI: Shows per-trace feedback columns + aggregate bar chart.")
        print(f"  API: mlflow.search_runs() also returns this — it's just a Run.")
        return eval_results.run_id

    except Exception as e:
        print(f"  [Error] {type(e).__name__}: {e}")
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 7 — LoggedModel (App Versions)
# ═══════════════════════════════════════════════════════════════════════════════
# UI: Experiments > Prompts & versions (the "Versions" part)
#
# LoggedModel = metadata snapshot of one version of your app.
# It is NOT a model file by default — it's a metadata hub that links:
#   - Git commit  (traceability)
#   - params      (configuration at that version)
#   - tags        (arbitrary labels)
#   - traces      (executions this version generated)
#   - eval runs   (results measured against this version)
#
# Once set as active, all subsequent @mlflow.trace calls are linked to it.

def section_7_logged_models():
    print("\n" + "═"*60)
    print("SECTION 7: LoggedModel — App Versions")
    print("  UI: Experiments > Prompts & versions")
    print("═"*60)

    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        git_commit = "no-git-abc123"

    # create_external_model: code + config live outside MLflow (in git, env vars, etc.)
    # Use this when your app is NOT packaged as an mlflow model artifact.
    model = mlflow.create_external_model(
        name=f"cheatsheet-rag-app-{git_commit}",
        model_type="rag-agent",
        params={
            # All params must be strings
            "llm_model": "databricks-claude-sonnet-4",
            "retrieval_k": "5",
            "temperature": "0.3",
            "chunk_size": "512",
        },
        tags={
            "git_commit": git_commit,
            "team": "ml-platform",
            "status": "dev",
        },
    )
    print(f"  Created LoggedModel:")
    print(f"    model_id:  {model.model_id}")
    print(f"    name:      {model.name}")
    print(f"    model_uri: {model.model_uri}")

    # Link subsequent traces to this version
    mlflow.set_active_model(model_id=model.model_id)
    print(f"\n  Active model set → subsequent traces will link to this version.")

    @mlflow.trace(name="versioned_request", span_type="CHAIN")
    def run_versioned(question: str) -> str:
        time.sleep(0.02)
        return f"v2 answer to: {question}"

    run_versioned("What changed in v2?")
    linked_trace_id = mlflow.get_last_active_trace_id()
    print(f"  Trace {linked_trace_id} is linked to model '{model.name}'")

    # Clear active model when done
    mlflow.set_active_model(name=None) if hasattr(mlflow, "set_active_model") else None

    print(f"\n  UI: Prompts & versions → see model version with params, tags,")
    print(f"      linked traces, and any evaluation runs that used model_id.")
    print(f"\n  Shorthand (auto-creates if name doesn't exist):")
    print(f"    mlflow.set_active_model(name='my-app-v2')  # simpler")
    print(f"    mlflow.create_external_model(...)           # full control")

    return model.model_id


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 8 — Prompts
# ═══════════════════════════════════════════════════════════════════════════════
# UI: Experiments > Prompts & versions (the "Prompts" part)
#
# Prompts = versioned LLM prompt templates stored in Unity Catalog.
# Stored as UC Functions. Require CREATE FUNCTION, EXECUTE, MANAGE on UC schema.
# Support aliases ("production", "staging") for zero-downtime rotation.
# Use {{variable}} syntax for template variables.

def section_8_prompts():
    print("\n" + "═"*60)
    print("SECTION 8: Prompts (UC Prompt Registry)")
    print("  UI: Experiments > Prompts & versions (Prompts tab)")
    print("═"*60)
    print(f"  Requires: CREATE FUNCTION, EXECUTE, MANAGE on {UC_CATALOG}.{UC_SCHEMA}")

    try:
        PROMPT_NAME = f"{UC_CATALOG}.{UC_SCHEMA}.rag_system_prompt"

        # Link experiment to the UC schema for prompt discovery in UI
        mlflow.set_experiment_tags({
            "mlflow.promptRegistryLocation": f"{UC_CATALOG}.{UC_SCHEMA}"
        })

        # Register v1
        prompt_v1 = mlflow.genai.register_prompt(
            name=PROMPT_NAME,
            template=(
                "You are a helpful assistant. Answer concisely.\n\n"
                "Context:\n{{context}}\n\n"
                "Question: {{question}}\n\nAnswer:"
            ),
            commit_message="Initial RAG prompt — concise style",
            tags={"use_case": "rag", "style": "concise"},
        )
        print(f"  Registered prompt v{prompt_v1.version}: {PROMPT_NAME}")

        # Register v2 (new version of same prompt)
        prompt_v2 = mlflow.genai.register_prompt(
            name=PROMPT_NAME,
            template=(
                "You are an expert assistant. Use ONLY the provided context to answer.\n"
                "If the context is insufficient, say 'I don't know'.\n\n"
                "Context:\n{{context}}\n\n"
                "Question: {{question}}\n\nAnswer:"
            ),
            commit_message="v2: stricter grounding, added fallback instruction",
            tags={"use_case": "rag", "style": "strict"},
        )
        print(f"  Registered prompt v{prompt_v2.version}: {PROMPT_NAME}")

        # Load a specific version and render it
        loaded = mlflow.genai.load_prompt(
            name_or_uri=PROMPT_NAME,
            version=str(prompt_v1.version),
        )
        rendered = loaded.format(
            context="MLflow is an open-source ML lifecycle platform.",
            question="What is MLflow?",
        )
        print(f"\n  Rendered prompt v1 (first 120 chars):")
        print(f"    {rendered[:120].strip()}...")

        print(f"\n  UI: Prompts & versions → '{PROMPT_NAME}'")
        print(f"      See version history, diff between v1 and v2,")
        print(f"      set aliases like 'production' for zero-downtime swaps.")

    except Exception as e:
        print(f"  [Skipped] {type(e).__name__}: {e}")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 9 — Labeling Schemas
# ═══════════════════════════════════════════════════════════════════════════════
# UI: Experiments > Evaluation > Labeling schemas
#
# LabelingSchema = reusable definition of "what question to ask a reviewer".
# Stored as an entity in MLflow backend. Referenced by LabelingSessions.
# Built-in schemas: schemas.EXPECTED_FACTS, schemas.EXPECTED_RESPONSE, schemas.GUIDELINES

def section_9_labeling_schemas():
    print("\n" + "═"*60)
    print("SECTION 9: Labeling Schemas")
    print("  UI: Experiments > Evaluation > Labeling schemas")
    print("═"*60)

    try:
        # Custom feedback schema: categorical rating
        quality_schema = schemas.create_label_schema(
            name="response_quality",
            type="feedback",
            title="Rate the overall response quality",
            input=schemas.InputCategorical(options=["Poor", "Fair", "Good", "Excellent"]),
            overwrite=True,
        )
        print(f"  Created schema: '{quality_schema.name}' (Feedback, categorical)")

        # Custom feedback schema: free text comment
        comment_schema = schemas.create_label_schema(
            name="reviewer_comment",
            type="feedback",
            title="Add a comment about what is wrong or missing",
            input=schemas.InputText(max_length=500),
            overwrite=True,
        )
        print(f"  Created schema: '{comment_schema.name}' (Feedback, text)")

        # Custom expectation schema: the "correct" answer
        expected_schema = schemas.create_label_schema(
            name="correct_answer",
            type="expectation",
            title="What should the correct answer be?",
            input=schemas.InputText(max_length=2000),
            overwrite=True,
        )
        print(f"  Created schema: '{expected_schema.name}' (Expectation, text)")

        print(f"\n  Built-in schemas (no setup needed):")
        print(f"    schemas.EXPECTED_FACTS    — list of required facts in the response")
        print(f"    schemas.EXPECTED_RESPONSE — the ideal verbatim response")
        print(f"    schemas.GUIDELINES        — pass/fail against custom guidelines")

        print(f"\n  UI: Labeling schemas tab → lists all schemas for this experiment.")
        return quality_schema, comment_schema, expected_schema

    except Exception as e:
        print(f"  [Error] {type(e).__name__}: {e}")
        return None, None, None


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 10 — Labeling Sessions
# ═══════════════════════════════════════════════════════════════════════════════
# UI: Experiments > Evaluation > Labeling sessions
#
# LabelingSession = a Run (labeling flavor) that queues traces for human review.
# It's the mechanism behind the "Review App" — the web UI for domain experts.
# After experts submit labels, Feedback/Expectation assessments land on the Traces.
#
# Also queryable via mlflow.search_runs() — it IS a Run.

def section_10_labeling_sessions(trace_ids: list, quality_schema, comment_schema, expected_schema):
    print("\n" + "═"*60)
    print("SECTION 10: Labeling Sessions (Human Review)")
    print("  UI: Experiments > Evaluation > Labeling sessions")
    print("═"*60)

    try:
        session = labeling.create_labeling_session(
            name="cheatsheet-review-q1-2026",
            assigned_users=[],  # add "expert@company.com" to email them
            label_schemas=[
                quality_schema.name if quality_schema else schemas.EXPECTED_RESPONSE,
                expected_schema.name if expected_schema else schemas.EXPECTED_FACTS,
            ],
        )
        print(f"  Created LabelingSession:")
        print(f"    labeling_session_id: {session.labeling_session_id}")
        print(f"    mlflow_run_id:       {session.mlflow_run_id}")
        print(f"    name:                {session.name}")

        # Add traces for review (send a sample of prod traces to experts)
        if trace_ids:
            traces_to_review = mlflow.search_traces(
                experiment_names=[EXPERIMENT_NAME],
                max_results=3,
            )
            if not traces_to_review.empty:
                session.add_traces(traces_to_review)
                print(f"  Added {len(traces_to_review)} traces to the review queue.")

        print(f"\n  Review App URL: share with domain experts to collect labels.")
        print(f"  When experts submit labels → Feedback/Expectation lands on each Trace.")
        print(f"\n  Because it's a Run, you can also query it:")
        print(f"    mlflow.search_runs(experiment_ids=[...]) → returns this session")
        print(f"\n  UI: Labeling sessions tab → click session → open Review App.")

        # List all labeling sessions
        all_sessions = labeling.get_labeling_sessions()
        print(f"\n  All labeling sessions in this experiment: {len(all_sessions)}")
        for s in all_sessions[:3]:
            print(f"    '{s.name}'  run_id={s.mlflow_run_id}")

        return session

    except Exception as e:
        print(f"  [Error] {type(e).__name__}: {e}")
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 11 — Production Monitoring (Databricks-managed, reference only)
# ═══════════════════════════════════════════════════════════════════════════════
# UI: Experiments > Evaluation > Judges  (the "registered scorers" section)
#
# Registered scorers run server-side on live production traces automatically.
# They do NOT introduce any new entity type — they just write Feedback onto Traces.
# Databricks-only. No equivalent in OSS MLflow.

def section_11_production_monitoring_reference():
    print("\n" + "═"*60)
    print("SECTION 11: Production Monitoring — Reference (Databricks-only)")
    print("  UI: Experiments > Evaluation > Judges")
    print("═"*60)
    print("""
  # Register a scorer so it runs server-side on every live trace
  from mlflow.genai.scorers import Safety, Guidelines, ScorerSamplingConfig

  safety = Safety()
  registered = safety.register(name="safety_prod")

  # Start it — now runs continuously on sampled live traffic
  active = registered.start(
      sampling_config=ScorerSamplingConfig(sample_rate=1.0)  # every trace
  )

  # Stop when done
  # active.stop()

  # Retroactively score past traces with a new scorer
  # active.backfill_scorers()

  # Notes:
  # - Scorers run on Databricks Serverless. ALL imports must be INSIDE the function body.
  # - They only write Feedback onto Traces — no new root entity.
  # - UI: Judges tab shows all registered scorers and their active/paused state.
  # - Same scorer class works in evaluate() (dev) AND .start() (prod) — by design.
""")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 12 — Read-back Summary (exploring the data model via API)
# ═══════════════════════════════════════════════════════════════════════════════

def section_12_readback():
    print("\n" + "═"*60)
    print("SECTION 12: Read-back — exploring entities via SDK")
    print("═"*60)

    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    client = mlflow.MlflowClient()

    # Traces (what the Traces tab shows)
    traces_df = mlflow.search_traces(experiment_names=[EXPERIMENT_NAME], max_results=5)
    print(f"  search_traces()  → {len(traces_df)} traces (TraceInfo rows)")
    if not traces_df.empty and "trace_id" in traces_df.columns:
        print(f"  Columns: {[c for c in traces_df.columns if not c.startswith('tags')][:8]}")

    # Runs = evaluation runs + labeling sessions (both are Runs)
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        max_results=20,
    )
    print(f"\n  search_runs()    → {len(runs)} runs (eval runs + labeling sessions)")
    for r in runs[:5]:
        run_type = r.data.tags.get("mlflow.runType", "unknown")
        name = r.data.tags.get("mlflow.runName", r.info.run_id[:8])
        print(f"    run_id={r.info.run_id[:12]}...  type={run_type!r:20s}  name={name!r}")

    # Labeling sessions
    all_sessions = labeling.get_labeling_sessions()
    print(f"\n  get_labeling_sessions() → {len(all_sessions)} sessions")

    print(f"\n  Entity summary for experiment '{EXPERIMENT_NAME}':")
    print(f"    Experiment  : 1 (the root)")
    print(f"    Traces      : {len(traces_df)} (search_traces)")
    print(f"    Runs        : {len(runs)} (search_runs — includes eval + labeling runs)")
    print(f"    Lab sessions: {len(all_sessions)} (get_labeling_sessions)")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

_sections_env = os.getenv("CHEATSHEET_SECTIONS", "all")
SECTIONS: list | str = (
    "all"
    if _sections_env.strip().lower() == "all"
    else [int(x.strip()) for x in _sections_env.split(",") if x.strip()]
)

def should_run(n: int) -> bool:
    return SECTIONS == "all" or n in SECTIONS

if __name__ == "__main__":
    print("MLflow GenAI Data Model Cheatsheet")
    print(f"Workspace: {os.getenv('DATABRICKS_HOST', '(DATABRICKS_HOST not set)')}")
    print(f"Experiment: {EXPERIMENT_NAME}")
    print(f"UC location: {UC_CATALOG}.{UC_SCHEMA}")

    experiment = section_0_experiment() if should_run(0) else mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    mlflow.set_experiment(EXPERIMENT_NAME)

    trace_ids = section_1_traces() if should_run(1) else []
    section_2_sessions() if should_run(2) else None
    section_3_assessments(trace_ids) if should_run(3) and trace_ids else None
    all_traces = section_4_search_traces() if should_run(4) else None

    eval_dataset, _ = section_5_datasets(all_traces) if should_run(5) else (None, None)
    section_6_evaluation_runs(eval_dataset) if should_run(6) else None
    section_7_logged_models() if should_run(7) else None
    section_8_prompts() if should_run(8) else None

    q_schema, c_schema, e_schema = section_9_labeling_schemas() if should_run(9) else (None, None, None)
    section_10_labeling_sessions(trace_ids, q_schema, c_schema, e_schema) if should_run(10) and trace_ids else None
    section_11_production_monitoring_reference() if should_run(11) else None
    section_12_readback() if should_run(12) else None

    print("\n" + "═"*60)
    print("Done. Check your Databricks workspace:")
    print(f"  Experiments → {EXPERIMENT_NAME}")
    print("═"*60)
