import httpx
import os
import json
from typing import TypedDict, List
import sys 
from typing import TypedDict
IN_COLAB = 'google.colab' in sys.modules

# --- FIX: Removed the problematic import for 'Part' ---
import google.generativeai as genai

from langgraph.graph import StateGraph, END
from google.colab import userdata

# --- Configuration for Google Colab ---
try:
  if IN_COLAB:
      from google.colab import userdata
      GEMINI_API_KEY = userdata.get('GEMINI_API_KEY')
      genai.configure(api_key=GEMINI_API_KEY)
  else:
      print("No Access to ENVIRONMENT_KEY") 
except Exception as e:
      raise ValueError("Could not find 'GOOGLE_API_KEY' in Colab secrets. Please follow the instructions to add it.") from e


#  --- Document Retrieval ---
doc_url = "https://slicedinvoices.com/pdf/wordpress-pdf-invoice-plugin-sample.pdf"
try:
    response = httpx.get(doc_url)
    response.raise_for_status()
    doc_data = response.content
    print(f"Successfully fetched document from {doc_url}")
except httpx.RequestError as e:
    print(f"Error: Could not retrieve the document from the URL: {e}")
    exit()

# --- AI Model Definition ---
model = genai.GenerativeModel(model_name="gemini-1.5-flash-latest")

# --- Agent State Definition ---
class GraphState(TypedDict):
    document_data: bytes
    potential_fields: List[str] # Output of Agent 1
    document_schema: dict       # Output of Agent 2
    extracted_data: dict        # Output of Agent 3

# --- Agent 1: Document Profiler ("The Scout") ---
def document_profiler_agent(state: GraphState):
    """
    Performs a high-level analysis of a document to identify potential data fields.
    """
    print("\n--- Invoking Document Profiler Agent ---")
    prompt = """
    You are an expert document analysis AI. Your task is to perform a "first pass" scan
    of the provided document and identify all of the key business entities and distinct data points.
    Do not extract the actual data values. Instead, list the names of the fields you find.
    IMPORTANT: Respond ONLY with a single raw JSON object containing a single key, "potential_fields",
    which is a list of strings representing the field names you identified.
    """
    pdf_part = {"mime_type": "application/pdf", "data": state['document_data']}
    response = model.generate_content([prompt, pdf_part])
    try:
        response_text = response.text.strip().replace('```json', '').replace('```', '').strip()
        profiler_output = json.loads(response_text)
        print("Document profiled successfully.")
        return {"potential_fields": profiler_output.get("potential_fields", [])}
    except (json.JSONDecodeError, AttributeError) as e:
        print(f"Error: Failed to parse JSON from Profiler Agent. Response: {getattr(response, 'text', 'N/A')}")
        return {"potential_fields": []}

# --- Agent 2: Schema Generator ("The Architect") ---
def generate_schema_agent(state: GraphState):
    """
    Takes a list of potential fields and formalizes them into a clean JSON schema.
    """
    print("\n--- Invoking Schema Generator Agent ---")
    potential_fields = state.get('potential_fields')
    if not potential_fields:
        print("Skipping schema generation because no potential fields were found.")
        return {"document_schema": {}}

    prompt = f"""
    You are an expert data architect. A document profiler has identified the following potential fields:
    {json.dumps(potential_fields)}

    Your job is to:
    1. Clean up these field names.
    2. Standardize them to snake_case (e.g., "Invoice Number" becomes "invoice_number").
    3. Infer the correct data type for each field (string, float, date).
    4. Construct a formal JSON schema object.

    IMPORTANT: Respond ONLY with the raw JSON object representing this schema.
    """
    response = model.generate_content(prompt)
    try:
        response_text = response.text.strip().replace('```json', '').replace('```', '').strip()
        generated_schema = json.loads(response_text)
        print("Schema generated successfully.")
        return {"document_schema": generated_schema}
    except (json.JSONDecodeError, AttributeError) as e:
        print(f"Error: Failed to parse JSON from Schema Agent. Response: {getattr(response, 'text', 'N/A')}")
        return {"document_schema": {}}

# --- Agent 3: Data Extractor ("The Worker") ---
def data_extractor_agent(state: GraphState):
    """
    Extracts data from the document based on the dynamically generated schema.
    """
    print("\n--- Invoking Data Extractor Agent ---")
    schema = state.get('document_schema')
    if not schema:
        print("Skipping data extraction because schema is missing.")
        return {"extracted_data": {}}

    properties = schema.get('properties', schema)
    if not isinstance(properties, dict) or not properties:
        print("Skipping data extraction: schema is missing a valid properties dictionary.")
        return {"extracted_data": {}}

    example_format = {key: "" for key in properties.keys()}
    prompt = f"""
    You are an expert data extraction AI. Based on the provided document, extract the
    relevant data points and return them in a JSON object that matches this exact structure:
    {json.dumps(example_format, indent=2)}
    IMPORTANT: Respond ONLY with a single raw JSON object containing the extracted data.
    """
    pdf_part = {"mime_type": "application/pdf", "data": state['document_data']}
    response = model.generate_content([prompt, pdf_part])
    try:
        response_text = response.text.strip().replace('```json', '').replace('```', '').strip()
        extracted_data = json.loads(response_text)
        print("Data extracted successfully.")
        return {"extracted_data": extracted_data}
    except (json.JSONDecodeError, AttributeError) as e:
        print(f"Error: Failed to parse JSON from Extractor Agent. Response: {getattr(response, 'text', 'N/A')}")
        return {"extracted_data": {}}

# --- Graph Definition and Execution ---
workflow = StateGraph(GraphState)
workflow.add_node("profiler", document_profiler_agent)
workflow.add_node("schema_generator", generate_schema_agent)
workflow.add_node("data_extractor", data_extractor_agent)

workflow.set_entry_point("profiler")
workflow.add_edge("profiler", "schema_generator")
workflow.add_edge("schema_generator", "data_extractor")
workflow.add_edge("data_extractor", END)
app = workflow.compile()

# --- Running the Application ---
if __name__ == "__main__":
    initial_state = {"document_data": doc_data}
    print("Starting the 3-agent document processing pipeline...")
    final_state = app.invoke(initial_state)

    print("\n--- Pipeline Finished ---")
    print("\nIdentified Potential Fields:")
    print(json.dumps(final_state.get('potential_fields', []), indent=2))
    print("\nFinal Generated Schema:")
    print(json.dumps(final_state.get('document_schema', {}), indent=2))
    print("\nFinal Extracted Data:")
    print(json.dumps(final_state.get('extracted_data', {}), indent=2))

