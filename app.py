
import os
from functools import lru_cache
from typing import TypedDict

import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END


load_dotenv()


class GroqConfigurationError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def get_llm() -> ChatGroq:
    model = os.getenv("GROQ_MODEL")
    api_key = os.getenv("GROQ_API_KEY")
    if not model or not api_key:
        raise GroqConfigurationError(
            "Set GROQ_MODEL and GROQ_API_KEY in your .env file before generating a guide."
        )

    return ChatGroq(model=model, temperature=0.3, api_key=api_key)


class AgentState(TypedDict):
    topic: str
    research: str
    notes: str
    quiz: str


# 4. AGENT 1 - RESEARCH AGENT

def research_agent(state: AgentState) -> dict[str, str]:
    response = get_llm().invoke([
        SystemMessage(
            content="You are a research expert. "
                    "Explain the given topic with key concepts "
                    "and important points."
        ),
        HumanMessage(content=state["topic"])
    ])

    return {
        "research": response.content
    }


# 5. AGENT 2 - CONTENT AGENT

def content_agent(state: AgentState) -> dict[str, str]:
    response = get_llm().invoke([
        SystemMessage(
            content="You are an educational content writer. "
                    "Convert the research into simple learning notes "
                    "with headings and examples."
        ),
        HumanMessage(content=state["research"])
    ])

    return {
        "notes": response.content
    }


# 6. AGENT 3 - QUIZ AGENT

def quiz_agent(state: AgentState) -> dict[str, str]:
    response = get_llm().invoke([
        SystemMessage(
            content="You are a quiz creator. "
                    "Create 5 multiple choice questions "
                    "with 4 options and correct answers "
                    "based on the given learning notes."
        ),
        HumanMessage(content=state["notes"])
    ])

    return {
        "quiz": response.content
    }


# 7. CREATE LANGGRAPH WORKFLOW

workflow = StateGraph(AgentState)

# Add agents as nodes
workflow.add_node("researcher", research_agent)
workflow.add_node("content_writer", content_agent)
workflow.add_node("quiz_creator", quiz_agent)

# Define execution sequence
workflow.add_edge(START, "researcher")
workflow.add_edge("researcher", "content_writer")
workflow.add_edge("content_writer", "quiz_creator")
workflow.add_edge("quiz_creator", END)

# Compile workflow
multi_agent = workflow.compile()

# 8. EXECUTE APPLICATION

def run_multi_agent(topic: str) -> AgentState:

    initial_state = {
        "topic": topic,
        "research": "",
        "notes": "",
        "quiz": ""
    }

    return multi_agent.invoke(initial_state)


def main() -> None:
    st.set_page_config(
        page_title="Multi-agent study guide",
        page_icon=":material/school:",
        layout="wide",
    )
    st.title("Multi-agent study guide")
    st.write(
        "Turn a topic into a research brief, clear learning notes, "
        "and a five-question quiz."
    )

    with st.sidebar:
        st.subheader("Your learning team")
        st.markdown(
            "1. **Research agent** gathers key concepts and important points.\n"
            "2. **Notes agent** turns the research into simple notes and examples.\n"
            "3. **Quiz agent** creates five multiple-choice review questions."
        )
        st.caption("Add GROQ_MODEL and GROQ_API_KEY to `.env` to run the agents.")

    with st.form("study_guide_form"):
        topic = st.text_input(
            "What would you like to learn about?",
            placeholder="For example, how solar panels work",
        )
        submitted = st.form_submit_button("Create study guide", type="primary")

    if "study_guide" not in st.session_state:
        st.session_state.study_guide = None

    if submitted:
        if not topic.strip():
            st.error("Enter a topic to create a study guide.")
        else:
            try:
                with st.status("Your agents are working...", expanded=True) as status:
                    st.write("Researching the topic, preparing notes, and creating a quiz.")
                    result = run_multi_agent(topic.strip())
                    status.update(
                        label="Your study guide is ready",
                        state="complete",
                        expanded=False,
                    )
            except GroqConfigurationError as error:
                st.error(str(error), title="Groq setup required")
            else:
                st.session_state.study_guide = result

    if st.session_state.study_guide:
        st.subheader(f"Study guide: {st.session_state.study_guide['topic']}")
        research_tab, notes_tab, quiz_tab = st.tabs(
            ["Research", "Learning notes", "Quiz"]
        )
        with research_tab:
            st.markdown(st.session_state.study_guide["research"])
        with notes_tab:
            st.markdown(st.session_state.study_guide["notes"])
        with quiz_tab:
            st.markdown(st.session_state.study_guide["quiz"])


main()
