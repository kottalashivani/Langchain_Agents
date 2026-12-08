
import os
import requests
import streamlit as st

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch

# Load API keys
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
OPENWEATHERMAP_API_KEY = os.getenv("OPENWEATHERMAP_API_KEY")

# Check API keys
if not GROQ_API_KEY:
    st.error("GROQ_API_KEY missing in .env")
    st.stop()

if not TAVILY_API_KEY:
    st.error("TAVILY_API_KEY missing in .env")
    st.stop()

# Configure Streamlit
st.set_page_config(
    page_title="AI Research Agent",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 AI Research Agent")
st.write("Ask questions about calculations, web search, and weather.")

# Create Groq model
model = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=GROQ_API_KEY
)

# Addition tool
@tool
def add(a: int, b: int) -> int:
    """Add two numbers together."""
    return a + b

# Multiplication tool
@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers."""
    return a * b

# Web search tool
search = TavilySearch(max_results=5)

# Weather tool
@tool
def get_weather(city: str) -> str:
    """Get current weather information for a city."""

    if not OPENWEATHERMAP_API_KEY:
        return "Weather API key is missing."

    url = "https://api.openweathermap.org/data/2.5/weather"

    params = {
        "q": city,
        "appid": OPENWEATHERMAP_API_KEY,
        "units": "metric"
    }

    response = requests.get(
        url,
        params=params,
        timeout=15
    )

    response.raise_for_status()
    data = response.json()

    temperature = data["main"]["temp"]
    humidity = data["main"]["humidity"]
    description = data["weather"][0]["description"]

    return (
        f"Weather in {city}: {description}. "
        f"Temperature: {temperature}°C. "
        f"Humidity: {humidity}%."
    )

# Create agent with all four tools
tools = [
    add,
    multiply,
    search,
    get_weather
]

agent = create_agent(
    model=model,
    tools=tools
)

st.success("AI Research Agent is ready!")

# User input
question = st.text_input("Enter your question:")

if st.button("Ask Agent"):
    if question.strip():

        with st.spinner("AI Agent is thinking..."):

            try:
                result = agent.invoke({
                    "messages": [
                        {
                            "role": "user",
                            "content": question
                        }
                    ]
                })

                answer = result["messages"][-1].content

                st.subheader("🤖 Agent Answer")
                st.write(answer)

            except Exception as e:
                st.error(f"Something went wrong: {e}")

    else:
        st.warning("Please enter a question.")
