from pathlib import Path
from neo4j import GraphDatabase
import concurrent.futures
import json
import re
import dotenv

from google import genai
from google.genai import types
from google.genai.types import HttpOptions
from pydantic import BaseModel, ConfigDict, Field, field_validator

CONSTRAINTS = [
    """
    CREATE INDEX lean_declaration_name IF NOT EXISTS
    FOR (d:LeanDeclaration)
    ON (d.name);
    """,
    """
    CREATE INDEX entity_labels IF NOT EXISTS
    FOR (e:Entity)
    ON (e.labels);
    """
]

MODULE_DIR = Path(__file__).resolve().parent
CYPHER_DIR = MODULE_DIR / "cypher"
PROMPT_DIR = MODULE_DIR / "prompts"

dotenv.load_dotenv()

GOOGLE_CLOUD_PROJECT = dotenv.get_key(dotenv.find_dotenv(), "GOOGLE_CLOUD_PROJECT")
GOOGLE_CLOUD_LOCATION = dotenv.get_key(dotenv.find_dotenv(), "GOOGLE_CLOUD_LOCATION")

# e.g. "Carleson.Antichain.TileCorrelation::decl-000079" — module path, "::", "decl-", then
# a zero-padded index (padLeft only guarantees a minimum width of 6, see Command.lean).
FL_ID_PATTERN = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*::decl-\d{6,}$"
)

class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(
        min_length=1,
        description="Name adapted from the NL node's name, narrowed to this claim's scope.",
    )
    content: str = Field(
        min_length=1,
        description="LaTeX content of the claim, adapted (not invented) from the NL node's content.",
    )
    FL_ids: list[str] = Field(
        min_length=1,
        description="Ids of the FL node(s) that formalize this claim, from the provided fl_nodes set.",
    )

    @field_validator("FL_ids")
    @classmethod
    def _validate_fl_id_format(cls, fl_ids: list[str]) -> list[str]:
        malformed = [fl_id for fl_id in fl_ids if not FL_ID_PATTERN.fullmatch(fl_id)]
        if malformed:
            raise ValueError(
                f"FL_ids not in 'MODULE::decl-######' format: {malformed}"
            )
        return fl_ids

class Judgment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claims: list[Claim] = Field(min_length=1)

def _judgment_schema(valid_fl_ids: list[str]) -> types.Schema:
    """Judgment schema with FL_ids constrained to this cluster's actual fl_node ids.

    Gemini's response_schema doesn't support a `pattern`/regex constraint on
    strings, but it does support `enum` — since the valid ids for a cluster are
    known up front, this rules out both malformed and hallucinated-but-well-formed
    ids, rather than only catching malformed ones after the fact.
    """
    return types.Schema(
        type=types.Type.OBJECT,
        properties={
            "claims": types.Schema(
                type=types.Type.ARRAY,
                min_items=1,
                items=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "name": types.Schema(type=types.Type.STRING),
                        "content": types.Schema(type=types.Type.STRING),
                        "FL_ids": types.Schema(
                            type=types.Type.ARRAY,
                            min_items=1,
                            items=types.Schema(type=types.Type.STRING, enum=valid_fl_ids),
                        ),
                    },
                    required=["name", "content", "FL_ids"],
                ),
            )
        },
        required=["claims"],
    )

def resolve_blueprint(URI, AUTH, DATABASE):
    with open(CYPHER_DIR / "bipartite" / "resolve_blueprint.cypher", "r", encoding="utf-8") as f:
        cypher_query = f.read()

    with GraphDatabase.driver(URI, auth=AUTH) as driver:
        with driver.session(database=DATABASE) as session:
            for constraint in CONSTRAINTS:
                session.run(constraint).consume()
            result = session.run(cypher_query)
            print(result.single())
            print("Blueprint resolution completed successfully.")

def resolve_formalization_dependencies(URI, AUTH, DATABASE):
    with open(CYPHER_DIR / "bipartite" / "resolve_formalization_dependencies.cypher", "r", encoding="utf-8") as f:
        cypher_query = f.read()

    with GraphDatabase.driver(URI, auth=AUTH) as driver:
        with driver.session(database=DATABASE) as session:
            for constraint in CONSTRAINTS:
                session.run(constraint).consume()
            result = session.run(cypher_query)
            print(result.single())
            print("Formalization dependencies resolution completed successfully.")

def _resolve_cluster(i, cluster, nl_id, fl_ids_i, system_prompt,judge_prompt, revision_prompt, resolve_query, client, driver, DATABASE):
    print(f"[cluster {i}] Querying LLM...")

    contents=json.dumps(cluster)
    judgment_schema = _judgment_schema(fl_ids_i)

    response = client.models.generate_content(
        model="gemini-2.5-pro",
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0,
            response_mime_type="application/json",
            response_schema=judgment_schema,
        )
    )

    llm_result = json.loads(response.text)
    Judgment.model_validate(llm_result)

    judge_input = json.dumps({"model_input": contents, "model_output": llm_result})

    print(f"[cluster {i}] LLM result: {llm_result}")

    verdict = client.models.generate_content(
        model="gemini-2.5-pro",
        contents=judge_input,
        config=types.GenerateContentConfig(
            system_instruction=judge_prompt,
            temperature=0,
            response_mime_type="application/json",
        )
    )

    if json.loads(verdict.text)['score'] == 5:

        print(f"[cluster {i}] Resolving...")

        with driver.session(database=DATABASE) as session:
            result = session.run(resolve_query, input=llm_result, NLid=nl_id, FLids=fl_ids_i)
            print(f"[cluster {i}] {result.single()}")

        print(f"[cluster {i}] Subclaims resolved successfully.")

    else:
        print("Revising...")

        revision_input = cluster | json.loads(verdict.text)
        
        response = client.models.generate_content(
            model="gemini-2.5-pro",
            contents=json.dumps(revision_input),
            config=types.GenerateContentConfig(
                system_instruction=revision_prompt,
                temperature=0,
                response_mime_type="application/json",
                response_schema=judgment_schema,
            )
        )

        revised_result = json.loads(response.text)
        Judgment.model_validate(revised_result)

        judge_input = json.dumps({"model_input": contents, "model_output": revised_result})

        verdict = client.models.generate_content(
        model="gemini-2.5-pro",
        contents=judge_input,
        config=types.GenerateContentConfig(
            system_instruction=judge_prompt,
            temperature=0,
            response_mime_type="application/json",
        )
        )

        if json.loads(verdict.text)['score'] == 5:

            print(f"[cluster {i}] Resolving...")

            with driver.session(database=DATABASE) as session:
                result = session.run(resolve_query, input=revised_result, NLid=nl_id, FLids=fl_ids_i)
                print(f"[cluster {i}] {result.single()}")

            print(f"[cluster {i}] Subclaims resolved successfully (with revision).")

        else:
            print("DENIED: " + verdict.text)

def resolve_subclaims(URI, AUTH, DATABASE, max_workers=8):
    with open(PROMPT_DIR / "resolve_subclaims.txt", "r", encoding="utf-8") as f:
        system_prompt = f.read()

    with open(PROMPT_DIR / "judge_prompt.txt", "r", encoding="utf-8") as f:
        judge_prompt = f.read()

    with open(PROMPT_DIR / "resolve_subclaims_with_feedback.txt", "r", encoding="utf-8") as f:
        system_prompt_post_judge = f.read()

    with open(CYPHER_DIR / "bipartite" / "collect_neighborhood_data.cypher", "r", encoding="utf-8") as f:
        data_query = f.read()

    with open(CYPHER_DIR / "bipartite" / "resolve_subclaims.cypher", "r", encoding="utf-8") as f:
        query = f.read()

    print("Fetching clusters from graph...")

    with GraphDatabase.driver(URI, auth=AUTH) as driver:
        with driver.session(database=DATABASE) as session:
            result = session.run(data_query)
            records = result.data()
            row = records[0]

            results = row['results']
            nl_ids  = row['nlIds']
            fl_ids  = row['flIds']

        print(f"Resolving {len(nl_ids)} clusters with up to {max_workers} in parallel...")

        client = genai.Client(vertexai=True,
                        project=GOOGLE_CLOUD_PROJECT,
                        location=GOOGLE_CLOUD_LOCATION,
                        http_options=HttpOptions(api_version="v1"))

        errors = {}

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    _resolve_cluster, i, results[i], nl_ids[i], fl_ids[i],
                    system_prompt, judge_prompt, system_prompt_post_judge, query, client, driver, DATABASE
                ): i
                for i in range(len(nl_ids))
            }

            for future in concurrent.futures.as_completed(futures):
                i = futures[future]
                try:
                    future.result()
                except Exception as e:
                    print(f"[cluster {i}] FAILED: {e}")
                    errors[i] = e

    if errors:
        print(f"{len(errors)}/{len(nl_ids)} cluster(s) failed: {sorted(errors)}")
    else:
        print(f"All {len(nl_ids)} clusters resolved successfully.")
