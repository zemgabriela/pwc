import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from utils.product_explainer_utils import ProductDocumentationExplainer, build_contextual_query

st.set_page_config(page_title="Documentation", page_icon="🤖")

st.title("DocumentGPT")

load_dotenv()

client = OpenAI()

explainer = ProductDocumentationExplainer("manual_collection")
conversation_history = []

welcome_message = "Welcome to the Chatbot! Type 'exit' to quit."
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": welcome_message}
]
    
# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if query := st.chat_input("How can I help you?"):
    # Display user message in chat message container
    with st.chat_message("user"):
        st.markdown(query)
    st.session_state.messages.append({"role": "user", "content": query}) # Add user message to chat history

    if query.lower() in ("exit", "quit"):
        with st.chat_message("assistant"):
            st.markdown("Goodbye!")
        st.session_state.messages.append({"role": "assistant", "content": "Goodbye!"})
        # break
        st.stop()

    # Build a context-aware query
    contextual_query = build_contextual_query(query, conversation_history)

    # Generate answer using the contextual query
    answer = explainer.explain_documentation(contextual_query, history=conversation_history)

    with st.chat_message("assistant"):
        st.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})

    # Update conversation memory
    conversation_history.append({"role": "user", "content": query})
    conversation_history.append({"role": "assistant", "content": answer})