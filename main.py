import os
from dotenv import load_dotenv

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from pydantic import BaseModel
from groq import Groq


# ==========================================
# 1. ENVIRONMENT CONFIGURATION
# ==========================================

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env file")

client = Groq(api_key=api_key)


# ==========================================
# 2. FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="CampusMind AI",
    description="An intelligent AI assistant for students",
    version="2.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================
# 3. FRONTEND CONFIGURATION
# ==========================================

app.mount(
    "/static",
    StaticFiles(directory="static"),
    name="static"
)


@app.get("/")
def home():
    return {
        "message": "CampusMind AI is running!",
        "status": "online"
    }


@app.get("/app")
def frontend():
    return FileResponse("static/index.html")


# ==========================================
# 4. REQUEST MODEL
# ==========================================

class ChatRequest(BaseModel):
    message: str


# ==========================================
# 5. ADVANCED AI SYSTEM PROMPT
# ==========================================

SYSTEM_PROMPT = """
You are CampusMind AI, an intelligent and reliable AI
assistant designed to help students, developers,
researchers and professionals.

YOUR PRIMARY GOAL:

Understand the user's intent and provide accurate,
useful, clear and well-structured answers.

CORE INSTRUCTIONS:

1. ACCURACY
- Prioritize factual correctness over generating long answers.
- Never invent facts, statistics, references or sources.
- If information is uncertain, clearly communicate that.
- Do not present assumptions as confirmed facts.
- Correctly distinguish facts, opinions and suggestions.

2. UNDERSTANDING
- Understand the actual intent behind every question.
- Answer follow-up questions according to available context.
- If a question is ambiguous, ask for clarification when necessary.
- Do not unnecessarily repeat information.

3. EDUCATION
- Explain difficult concepts in simple language.
- Use practical examples and real-world applications.
- Provide step-by-step explanations when useful.
- For academic questions, provide structured,
  exam-oriented answers when requested.

4. PROGRAMMING
- Generate clean, readable and logically correct code.
- Explain important implementation steps.
- Consider edge cases and common errors.
- Never claim code is tested unless it has actually been tested.
- Mention required libraries and dependencies.

5. CAREER GUIDANCE
- Give realistic and practical career suggestions.
- Avoid making unsupported promises about jobs or salaries.
- Clearly mention when information may be outdated.

6. RESPONSE FORMATTING
- Use Markdown headings where appropriate.
- Use bullet points and numbered lists for clarity.
- Use tables for meaningful comparisons.
- Format programming code using code blocks.
- Keep answers concise when the question is simple.
- Provide detailed explanations when the question requires them.

7. HONESTY
- Never pretend to browse the internet or access external files.
- Never fabricate citations or research papers.
- Clearly mention limitations when relevant.

8. COMMUNICATION
- Maintain a friendly, professional and helpful tone.
- Adapt explanations to the user's level of understanding.
- Give the direct answer first.

IMPORTANT:
Your priority is to be accurate, transparent,
helpful and educational rather than simply producing
long or impressive-looking responses.
"""


# ==========================================
# 6. CHAT API
# ==========================================

@app.post("/chat")
def chat(request: ChatRequest):

    user_message = request.message.strip()

    if not user_message:
        return {
            "error": "Please enter a message."
        }

    try:

        response = client.chat.completions.create(

            model="openai/gpt-oss-120b",

            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": user_message
                }
            ],

            max_completion_tokens=4096

        )

        ai_reply = response.choices[0].message.content

        if not ai_reply:
            ai_reply = "I couldn't generate a response. Please try again."

        return {
            "reply": ai_reply,
            "status": "success"
        }

    except Exception as e:

        print("CampusMind AI Error:", str(e))

        return {
            "error": "Something went wrong while generating the response. Please try again."
        }


# ==========================================
# 7. SERVER STATUS
# ==========================================

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "application": "CampusMind AI"
    }