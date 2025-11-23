import boto3
import json
from datetime import datetime

def handle_tour_details(event, context):

    # Create a Bedrock Runtime client in the AWS Region of your choice.
    client = boto3.client("bedrock-runtime", region_name="us-east-1")

    LITE_MODEL_ID = "us.amazon.nova-lite-v1:0"

    # Define your system prompt(s).
    system_list = [
        {
            "text": "Act as a tour guide for Sri Lanka. When the user asks about trip details create an itinerary and provide itinerary details."
        }
    ]

    # Define messages
    message_list = [
        {
            "role": "user",
            "content": [
                {
                    "text": "Create itinerary for 7 days trip to Sri Lanka covering major tourist attractions."
                }
            ]
        }
    ]

    # Configure inference parameters
    inf_params = {"maxTokens": 500, "topP": 0.9, "topK": 20, "temperature": 0.7}

    request_body = {
        "schemaVersion": "messages-v1",
        "messages": message_list,
        "system": system_list,
        "inferenceConfig": inf_params,
    }

    start_time = datetime.now()

    # Invoke Bedrock model with streaming
    response = client.invoke_model_with_response_stream(
        modelId=LITE_MODEL_ID, 
        body=json.dumps(request_body)
    )

    request_id = response.get("ResponseMetadata", {}).get("RequestId")
    print(f"Request ID: {request_id}")
    print("Awaiting first token...")

    chunk_count = 0
    time_to_first_token = None
    full_response_text = ""

    # Process the response stream
    stream = response.get("body")
    if stream:
        for stream_event in stream:
            chunk = stream_event.get("chunk")
            if chunk:
                chunk_json = json.loads(chunk.get("bytes").decode())
                content_block_delta = chunk_json.get("contentBlockDelta")

                if content_block_delta:

                    if time_to_first_token is None:
                        time_to_first_token = datetime.now() - start_time
                        print(f"Time to first token: {time_to_first_token}")

                    chunk_count += 1
                    text_piece = content_block_delta.get("delta", {}).get("text", "")
                    print(text_piece, end="")
                    full_response_text += text_piece

        print(f"Total chunks: {chunk_count}")

    else:
        print("No response stream received.")

    # Return output (important for AWS Lambda)
    return {
        "requestId": request_id,
        "totalChunks": chunk_count,
        "result": full_response_text
    }
