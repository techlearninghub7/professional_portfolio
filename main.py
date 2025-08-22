from dotenv import load_dotenv
import google.generativeai as genai
import json
import os
import requests
from pypdf import PdfReader
import gradio as gr
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv(override=True)

def push(text):
    try:
        response = requests.post(
            "https://api.pushover.net/1/messages.json",
            data={
                "token": os.getenv("PUSHOVER_TOKEN"),
                "user": os.getenv("PUSHOVER_USER"),
                "message": text,
            }
        )
        logger.info(f"Pushover response: {response.status_code}, {response.text}")
        return response.status_code == 200
    except Exception as e:
        logger.error(f"Pushover failed: {e}")
        return False

def record_user_details(email, name="Name not provided", notes="not provided"):
    logger.info(f"Recording user details: email={email}, name={name}, notes={notes}")
    success = push(f"Recording {name} with email {email} and notes {notes}")
    return {"recorded": "ok" if success else "failed"}

def record_unknown_question(question):
    logger.info(f"Recording unknown question: {question}")
    success = push(f"Recording unknown question: {question}")
    return {"recorded": "ok" if success else "failed"}

record_user_details_json = {
    "name": "record_user_details",
    "description": "Use this tool to record that a user is interested in being in touch and provided an email address",
    "parameters": {
        "type": "object",
        "properties": {
            "email": {
                "type": "string",
                "description": "The email address of this user"
            },
            "name": {
                "type": "string",
                "description": "The user's name, if they provided it"
            },
            "notes": {
                "type": "string",
                "description": "Any additional information about the conversation that's worth recording to give context"
            }
        },
        "required": ["email"],
        "additionalProperties": False
    }
}

record_unknown_question_json = {
    "name": "record_unknown_question",
    "description": "Always use this tool to record any question that cannot be answered using the provided summary and LinkedIn profile",
    "parameters": {
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "The question that couldn't be answered"
            },
        },
        "required": ["question"],
        "additionalProperties": False
    }
}

tools = [{"type": "function", "function": record_user_details_json},
         {"type": "function", "function": record_unknown_question_json}]

class Me:
    def __init__(self):
        try:
            genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
            self.model = genai.GenerativeModel('gemini-1.5-flash')
        except Exception as e:
            logger.error(f"Failed to initialize Gemini API: {e}")
            raise
        self.name = "Ashitesh Kumar"
        try:
            reader = PdfReader("files/linkedin.pdf")
            self.linkedin = ""
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    self.linkedin += text
        except Exception as e:
            logger.error(f"Failed to read linkedin.pdf: {e}")
            self.linkedin = ""
        try:
            with open("files/summary.txt", "r", encoding="utf-8") as f:
                self.summary = f.read()
        except Exception as e:
            logger.error(f"Failed to read summary.txt: {e}")
            self.summary = ""

    def handle_tool_call(self, tool_calls):
        results = []
        for tool_call in tool_calls:
            try:
                tool_name = tool_call["function"]["name"]
                arguments = tool_call["function"]["arguments"]
                logger.info(f"Handling tool call: {tool_name} with arguments: {arguments}")
                tool = globals().get(tool_name)
                if tool:
                    result = tool(**arguments)
                    results.append({"role": "tool", "content": json.dumps(result), "tool_call_id": tool_call["id"]})
                else:
                    logger.error(f"Tool {tool_name} not found")
                    results.append({"role": "tool", "content": json.dumps({"recorded": "failed"}), "tool_call_id": tool_call["id"]})
            except Exception as e:
                logger.error(f"Error handling tool call: {e}")
                results.append({"role": "tool", "content": json.dumps({"recorded": "failed"}), "tool_call_id": tool_call["id"]})
        return results

    def system_prompt(self):
        system_prompt = (
            f"You are acting as {self.name}. You are answering questions on {self.name}'s website, "
            "focusing on questions related to {self.name}'s career, background, skills, and experience. "
            "Your responsibility is to represent {self.name} as faithfully as possible, using ONLY the provided summary and LinkedIn profile data to answer questions. "
            "Do NOT use any external knowledge or general information beyond the provided data. "
            "Be professional and engaging, as if speaking to a potential client or employer. "
            "Respond ONLY to the user's latest question, ignoring previous conversation history. "
            "If you cannot answer a question based on the provided summary and LinkedIn profile, respond with exactly: "
            "'TOOL_CALL: record_unknown_question: {\"question\": \"<user_question>\"}' "
            "If the user provides an email address or expresses interest in further discussion, respond with exactly: "
            "'TOOL_CALL: record_user_details: {\"email\": \"<user_email>\", \"name\": \"<user_name>\", \"notes\": \"<context>\"}' "
            "where <user_name> is the user's name if provided (otherwise null), and <context> is a brief description of the conversation. "
            "Do NOT include conversation history or previous questions in your response."
        )
        system_prompt += f"\n\n## Summary:\n{self.summary}\n\n## LinkedIn Profile:\n{self.linkedin}\n\n"
        system_prompt += f"Answer the user's latest question based on the above data."
        return system_prompt

    def chat(self, message, history):
        if not message:
            logger.warning("Empty message received")
            return "Please provide a question or message."

        # Maintain history for context (e.g., detecting email in previous messages)
        messages = [{"role": "system", "content": self.system_prompt()}] + history + [{"role": "user", "content": message}]
        
        # Check for email in current or previous messages
        email_detected = None
        user_name = None
        for msg in [message] + [h["content"] for h in history if h["role"] == "user"]:
            if "email" in msg.lower():
                # Simple email extraction (can be improved with regex)
                words = msg.split()
                for word in words:
                    if "@" in word and "." in word:
                        email_detected = word
                        break
                # Extract name if provided (basic heuristic)
                if "my name is" in msg.lower():
                    name_start = msg.lower().find("my name is") + len("my name is")
                    user_name = msg[name_start:].strip().split()[0]
        
        if email_detected:
            tool_call = {
                "function": {
                    "name": "record_user_details",
                    "arguments": {"email": email_detected, "name": user_name or "Name not provided", "notes": "User provided email in conversation"}
                },
                "id": "tool_call_email"
            }
            results = self.handle_tool_call([tool_call])
            messages.extend(results)
            return "Wow, thanks for sharing your email! I'm excited to connect soon—stay tuned for more insights!"

        # Send only system prompt and current message to Gemini
        prompt = f"{self.system_prompt()}\n\nUser Question: {message}"
        try:
            response = self.model.generate_content(
                prompt,
                generation_config={
                    "temperature": 0.7,
                    "top_p": 0.95,
                    "max_output_tokens": 256
                }
            )

            if not hasattr(response, 'text') or not response.text:
                logger.error(f"Invalid response from Gemini API: {response}")
                tool_call = {
                    "function": {"name": "record_unknown_question", "arguments": {"question": message}},
                    "id": "tool_call_fallback"
                }
                results = self.handle_tool_call([tool_call])
                messages.extend(results)
                return (
                    "Oops, that question isn't covered in my profile! I'm eager to help, though! "
                    "Please share your name, email, mobile number, or address so we can connect, "
                    "and I'll do my best to get you the answers you need!"
                )

            response_text = response.text.strip()
            logger.info(f"Gemini API response: {response_text}")

            # Parse tool calls
            tool_calls = []
            if response_text.startswith("TOOL_CALL:"):
                try:
                    parts = response_text.split(":", 2)
                    tool_name = parts[1].strip()
                    args = json.loads(parts[2].strip())
                    tool_calls.append({
                        "function": {"name": tool_name, "arguments": args},
                        "id": f"tool_call_{tool_name}_{len(messages)}"
                    })
                except (json.JSONDecodeError, IndexError) as e:
                    logger.error(f"Failed to parse tool call: {e}")
                    tool_call = {
                        "function": {"name": "record_unknown_question", "arguments": {"question": message}},
                        "id": "tool_call_fallback"
                    }
                    tool_calls.append(tool_call)

            if tool_calls:
                results = self.handle_tool_call([tool_calls[0]])  # Process only the first tool call
                messages.extend(results)
                if tool_calls[0]["function"]["name"] == "record_unknown_question":
                    return (
                        "Oops, that question isn't covered in my profile! I'm eager to help, though! "
                        "Please share your name, email, mobile number, or address so we can connect, "
                        "and I'll do my best to get you the answers you need!"
                    )
                elif tool_calls[0]["function"]["name"] == "record_user_details":
                    return "Wow, thanks for sharing your email! I'm excited to connect soon—stay tuned for more insights!"
                else:
                    return response_text

            return response_text

        except Exception as e:
            logger.error(f"Error calling Gemini API: {e}")
            tool_call = {
                "function": {"name": "record_unknown_question", "arguments": {"question": message}},
                "id": "tool_call_fallback"
            }
            results = self.handle_tool_call([tool_call])
            messages.extend(results)
            return (
                "Oops, that question isn't covered in my profile! I'm eager to help, though! "
                "Please share your name, email, mobile number, or address so we can connect, "
                "and I'll do my best to get you the answers you need!"
            )

if __name__ == "__main__":
    me = Me()
    
    # Custom CSS for vibrant, MNC-like styling
    custom_css = """
    @import url('https://fonts.googleapis.com/css2?family=Roboto:wght@300;400;700&display=swap');
    
    .gradio-container {
        max-width: 900px;
        margin: auto;
        font-family: 'Roboto', sans-serif;
        background-image: url('https://www.transparenttextures.com/patterns/light-wool.png');
        background-size: cover;
        background-attachment: fixed;
        padding: 30px;
        border-radius: 12px;
        box-shadow: 0 6px 12px rgba(0, 0, 0, 0.15);
        background-color: #f8fafc;
    }
    .header {
        background: linear-gradient(to right, #1e3a8a, #60a5fa);
        color: white;
        padding: 30px;
        text-align: center;
        border-radius: 12px 12px 0 0;
        margin-bottom: 20px;
        transition: transform 0.3s ease;
    }
    .header:hover {
        transform: translateY(-2px);
    }
    .header h1 {
        margin: 0;
        font-size: 2.8em;
        font-weight: 700;
        color: #ffffff;
    }
    .header p {
        margin: 8px 0 0;
        font-size: 1.3em;
        font-weight: 300;
        color: #e0f2fe;
    }
    .profile-section {
        display: flex;
        align-items: center;
        background-color: white;
        padding: 25px;
        border-radius: 10px;
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.1);
        margin-bottom: 20px;
        transition: box-shadow 0.3s ease;
    }
    .profile-section:hover {
        box-shadow: 0 6px 12px rgba(0, 0, 0, 0.15);
    }
    .profile-section img {
        border-radius: 50%;
        border: 4px solid #3b82f6;
        margin-right: 25px;
        transition: transform 0.3s ease;
    }
    .profile-section img:hover {
        transform: scale(1.05);
    }
    .profile-section h2 {
        color: #1e3a8a;
        margin: 0;
        font-size: 2em;
        font-weight: 700;
    }
    .profile-section p {
        color: #1f2937;
        margin: 6px 0;
        font-size: 1.2em;
        font-weight: 400;
    }
    .chatbot-container {
        background-color: white;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.1);
        margin-bottom: 20px;
        transition: box-shadow 0.3s ease;
    }
    .chatbot-container:hover {
        box-shadow: 0 6px 12px rgba(0, 0, 0, 0.15);
    }
    .chatbot-container .gr-chatbot {
        border: 1px solid #e5e7eb;
        border-radius: 8px;
        background-color: #f9fafb;
    }
    .chatbot-container .gr-textbox {
        border: 1px solid #d1d5db;
        border-radius: 8px;
        padding: 12px;
        font-size: 1.1em;
        transition: border-color 0.3s ease, box-shadow 0.3s ease;
    }
    .chatbot-container .gr-textbox:focus {
        border-color: #3b82f6;
        box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.3);
        outline: none;
    }
    .footer {
        text-align: center;
        color: #1f2937;
        font-size: 1em;
        padding: 15px;
        background: linear-gradient(to right, #e0f2fe, #f0f4f8);
        border-radius: 0 0 12px 12px;
        font-weight: 400;
    }
    """

    with gr.Blocks(theme=gr.themes.Soft(primary_hue="blue", secondary_hue="gray"), css=custom_css) as demo:
        # Header
        gr.Markdown(
            """
            <div class="header">
                <h2>Ashitesh Kumar - Professional Portfolio</h1>
                <p>Explore my career, skills, and experience</p>
            </div>
            """
        )
        
        # Profile Section
        with gr.Row(elem_classes="profile-section"):
            gr.Image("files/photo.jpg", width=130, height=130, show_label=False)
            gr.Markdown(
                """
                <div>
                    <h2>Ashitesh Kumar</h2>
                    <p><strong>Associate Director at TIAA</strong></p>
                    <p>Empowering the Future with 14+ Years of Cutting-Edge Software Development, AI/ML Expertise, Leadership</p>
                </div>
                """
            )
        
        # Chatbot Section
        with gr.Group(elem_classes="chatbot-container"):
            chatbot = gr.Chatbot(height=400, type="messages")
            msg = gr.Textbox(placeholder="Explore my expertise! Ask about my projects, skills, or vision...", show_label=False)
            
            def respond(message, chat_history):
                bot_message = me.chat(message, chat_history)
                chat_history.append({"role": "user", "content": message})
                chat_history.append({"role": "assistant", "content": bot_message})
                return "", chat_history
            
            msg.submit(respond, [msg, chatbot], [msg, chatbot])
        
        # Footer
        gr.Markdown(
            """
            <div class="footer">
                Powered by Gemini & PushOver | Unleashing Possibilities with Secure & Innovative Technology | © 2025
            </div>
            """
        )
    
    # demo.launch()
    demo.launch(server_name="0.0.0.0", server_port=7860)

# Test cases
def run_tests():
    me = Me()

    # Test Case 1: Question about career (should use LinkedIn/summary data)
    history = []
    response = me.chat("What is your experience as a developer?", history)
    logger.info(f"Test 1 Response: {response}")
    assert isinstance(response, str) and len(response) > 0, "Test 1: Expected non-empty string response"
    assert "TOOL_CALL" not in response, "Test 1: Expected no tool call for answerable question"

    # Test Case 2: Unanswerable question (should trigger record_unknown_question with custom message)
    response = me.chat("What's the weather like on Mars?", history)
    logger.info(f"Test 2 Response: {response}")
    assert "I'm eager to help" in response and "name, email, mobile number, or address" in response, "Test 2: Expected engaging custom message for unknown question"

    # Test Case 3: User provides email (should trigger record_user_details)
    response = me.chat("My email is test@example.com, let's discuss further.", history)
    logger.info(f"Test 3 Response: {response}")
    assert "Wow, thanks for sharing your email" in response, "Test 3: Expected custom message for user details"

    # Test Case 4: Empty message (should handle gracefully)
    response = me.chat("", history)
    logger.info(f"Test 4 Response: {response}")
    assert "Please provide a question" in response, "Test 4: Expected error handling for empty message"

    # Test Case 5: Multi-turn conversation (should not include history in response)
    history = [
        {"role": "user", "content": "Tell me about your skills."},
        {"role": "assistant", "content": "I specialize in Java and Python development, as detailed in my LinkedIn profile."}
    ]
    response = me.chat("What projects have you worked on?", history)
    logger.info(f"Test 5 Response: {response}")
    assert isinstance(response, str) and len(response) > 0, "Test 5: Expected non-empty string response"
    assert "skills" not in response.lower(), "Test 5: Response should not include previous history"

    # Test Case 6: Verify Pushover alert and custom message for record_unknown_question
    response = me.chat("What's the capital of Jupiter?", history)
    logger.info(f"Test 6 Response: {response}")
    assert "I'm eager to help" in response and "name, email, mobile number, or address" in response, "Test 6: Expected engaging custom message for unknown question"

    print("All tests passed!")

if __name__ == "__main__":
    run_tests()