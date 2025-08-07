import requests
import json
import gradio as gr

# Ollama API URL
OLLAMA_URL = "http://localhost:11434/api/generate"

def test_api(api_url, method="GET", headers=None, payload=None, expected_fields="", expect_json=True):
    """
    Function to test an API endpoint and validate the response using Ollama AI.
    """
    response_data = None
    try:
        # Parse headers and payload from JSON strings
        headers = json.loads(headers) if headers else {}
        payload = json.loads(payload) if payload else {}
        expected_fields_list = [f.strip() for f in expected_fields.split(",") if f.strip()]
        expected_fields_str = ", ".join(expected_fields_list) if expected_fields_list else "None provided"

        # Make the API request
        if method.upper() == "GET":
            response = requests.get(api_url, headers=headers, params=payload)
        elif method.upper() == "POST":
            response = requests.post(api_url, headers=headers, json=payload)
        else:
            return "❌ Error: Unsupported HTTP method", None

        response_time = response.elapsed.total_seconds() * 1000  # in ms

        try:
            response_data = response.json() if expect_json else response.text
        except ValueError:
            return "❌ Error: Response is not valid JSON and 'expect_json' is True.", None

        # Build prompt for validation via Ollama
        prompt = (
            f"You are an API response validator.\n\n"
            f"Analyze the following API response:\n{response_data}\n\n"
            f"Response Time: {response_time:.2f}ms\n\n"
            f"The expected fields are: {expected_fields_str}\n\n"
            f"Please:\n"
            f"1. Confirm if all expected fields are present.\n"
            f"2. List any missing fields.\n"
            f"3. Give a brief summary of the API response structure."
        )

        # Send prompt to Ollama
        ai_payload = {
            "model": "qwen2.5",
            "prompt": prompt,
            "stream": False,
        }
        ai_response = requests.post(OLLAMA_URL, json=ai_payload)

        if ai_response.status_code == 200:
            validation_feedback = ai_response.json().get("response", "No validation feedback returned")
        else:
            validation_feedback = "❌ Failed to get validation feedback from AI model"

        # Format the output
        output = (
            f"✅ API Test Result:\n"
            f"- Status Code: {response.status_code}\n"
            f"- Response Time: {response_time:.2f}ms\n"
            f"- Validation Feedback:\n{validation_feedback}"
        )
        return output, response_data

    except requests.RequestException as e:
        return f"❌ Request failed: {str(e)}", response_data
    except json.JSONDecodeError as e:
        return f"❌ JSON Error: {str(e)}", response_data

# Gradio UI
interface = gr.Interface(
    fn=test_api,
    inputs=[
        gr.Textbox(label="API URL"),
        gr.Radio(["GET", "POST"], label="HTTP Method", value="GET"),
        gr.Textbox(label="Headers (JSON format)", placeholder='{"Authorization": "Bearer YOUR_TOKEN"}'),
        gr.Textbox(label="Payload (JSON format)", placeholder='{"key": "value"}'),
        gr.Textbox(label="Expected Fields (comma-separated)", placeholder="id, title, body"),
        gr.Checkbox(label="Expect JSON Response", value=True)
    ],
    outputs=[
        gr.Textbox(label="Test Results"),
        gr.JSON(label="API Response")
    ],
    title="🧪 AI API Tester",
    description="Test any API and validate the response fields using your local Ollama model.",
)

# Launch app
if __name__ == "__main__":
    interface.launch()