import json
import boto3
import os
# import snowflake.connector # Use snowflake-connector-python in real deployment

# Initialize AWS clients
bedrock_client = boto3.client('bedrock-runtime')

def get_system_prompt():
    prompt_path = os.path.join(os.path.dirname(__file__), "system_prompt.txt")
    with open(prompt_path, "r") as f:
        return f.read()

def generate_sql_and_narrative(user_query: str):
    """
    Calls Bedrock (Claude 3.5 Sonnet) to generate SQL and a narrative summary.
    """
    system_prompt = get_system_prompt()
    
    # Claude 3 Messages API format
    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 1000,
        "system": system_prompt,
        "messages": [
            {
                "role": "user",
                "content": user_query
            }
        ],
        "temperature": 0.0 # Deterministic JSON generation
    }
    
    try:
        response = bedrock_client.invoke_model(
            modelId="anthropic.claude-3-sonnet-20240229-v1:0",
            contentType="application/json",
            accept="application/json",
            body=json.dumps(body)
        )
        
        response_body = json.loads(response.get('body').read())
        output_text = response_body['content'][0]['text']
        
        # Parse the JSON response
        result = json.loads(output_text)
        return result
    except Exception as e:
        print(f"Error invoking Bedrock: {e}")
        return {"sql": None, "narrative": "Sorry, I couldn't generate a response."}

def execute_snowflake_query(sql: str):
    """
    Mocks executing the query against Snowflake.
    In production, this would use snowflake.connector.
    """
    # Guardrail check
    sql_upper = sql.upper()
    if any(forbidden in sql_upper for forbidden in ["INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE"]):
        raise ValueError("Only read-only SELECT queries are allowed.")
    
    print(f"Executing SQL on Snowflake:\n{sql}")
    # sf_conn = snowflake.connector.connect(
    #     user=os.environ.get('SNOWFLAKE_USER'),
    #     password=os.environ.get('SNOWFLAKE_PASSWORD'),
    #     account=os.environ.get('SNOWFLAKE_ACCOUNT'),
    #     warehouse='COMPUTE_WH',
    #     database=os.environ.get('SNOWFLAKE_DATABASE'),
    #     schema=os.environ.get('SNOWFLAKE_SCHEMA'),
    # )
    # cur = sf_conn.cursor()
    # cur.execute(sql)
    # columns = [desc[0] for desc in cur.description]
    # rows = cur.fetchall()
    # return [dict(zip(columns, row)) for row in rows]
    
    # Mock return for demo purposes
    return [
        {"REGION": "EMEA", "PROJECTED_REVENUE": 42800000},
        {"REGION": "AMER", "PROJECTED_REVENUE": 55100000},
        {"REGION": "APAC", "PROJECTED_REVENUE": 21300000}
    ]

def lambda_handler(event, context):
    """
    API Gateway integration handler.
    Expects JSON body: {"query": "What if ..."}
    """
    try:
        body = json.loads(event.get('body', '{}'))
        user_query = body.get('query')
        
        if not user_query:
            return {
                "statusCode": 400,
                "body": json.dumps({"error": "Missing 'query' parameter."})
            }
        
        # 1. GenAI transforms intent to SQL
        genai_result = generate_sql_and_narrative(user_query)
        sql = genai_result.get('sql')
        narrative = genai_result.get('narrative')
        
        if not sql:
            return {
                "statusCode": 500,
                "body": json.dumps({"error": "Failed to generate SQL.", "narrative": narrative})
            }
        
        # 2. Execute SQL against Snowflake PREDICTIONS schema
        data = execute_snowflake_query(sql)
        
        # 3. (Optional) Could perform a second pass to Bedrock to refine narrative with real data
        # For latency < 8s as required by spec, returning data + base narrative directly
        
        return {
            "statusCode": 200,
            "headers": {
                "Content-Type": "application/json",
                "Access-Control-Allow-Origin": "*" # Enable CORS for frontend widget
            },
            "body": json.dumps({
                "query": user_query,
                "sql_executed": sql,
                "narrative": narrative, # Basic narrative
                "data": data
            })
        }
    except Exception as e:
        import traceback
        return {
            "statusCode": 500,
            "body": json.dumps({
                "error": str(e),
                "trace": traceback.format_exc()
            })
        }
