# app.py

import os
import time
import base64
from dotenv import load_dotenv
import streamlit as st
from vectors import EmbeddingsManager
from chatbot import ChatbotManager

# Load environment variables
load_dotenv()

# ---------- Helper Functions ----------
def displayPDF(file):
    """Display uploaded PDF in iframe."""
    base64_pdf = base64.b64encode(file.read()).decode("utf-8")
    pdf_display = f'<iframe src="data:application/pdf;base64,{base64_pdf}" width="100%" height="600" type="application/pdf"></iframe>'
    st.markdown(pdf_display, unsafe_allow_html=True)

# ---------- Initialize Session State ----------
for key in ["temp_pdf_path", "chatbot_manager", "messages"]:
    if key not in st.session_state:
        st.session_state[key] = None if key != "messages" else []

# ---------- Page Configuration ----------
st.set_page_config(page_title="Document Buddy App", layout="wide", initial_sidebar_state="expanded")

# ---------- Sidebar ----------
with st.sidebar:
    st.image("logo.png", use_column_width=True)
    st.markdown("### 📚 Your Personal Document Assistant")
    st.markdown("---")
    menu = ["🏠 Home", "🤖 Chatbot", "📧 Contact"]
    choice = st.selectbox("Navigate", menu)

# ---------- Home ----------
if choice == "🏠 Home":
    st.title("📄 Document Buddy App")
    st.markdown("""
    Welcome to **Document Buddy App**! 🚀  
    Powered by *Llama 3.2*, *BGE Embeddings*, and *Qdrant* (local Docker).  
    """)

# ---------- Chatbot ----------
elif choice == "🤖 Chatbot":
    st.title("🤖 Chatbot Interface (Llama 3.2 RAG 🦙)")
    st.markdown("---")
    col1, col2, col3 = st.columns(3)

    # Upload PDF
    with col1:
        st.header("📂 Upload Document")
        uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])
        if uploaded_file:
            st.success("📄 File Uploaded Successfully!")
            st.markdown(f"**Filename:** {uploaded_file.name}")
            st.markdown(f"**File Size:** {uploaded_file.size} bytes")
            displayPDF(uploaded_file)
            temp_pdf_path = "temp.pdf"
            with open(temp_pdf_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            st.session_state["temp_pdf_path"] = temp_pdf_path

    # Create Embeddings
    with col2:
        st.header("🧠 Embeddings")
        if st.checkbox("✅ Create Embeddings"):
            if not st.session_state["temp_pdf_path"]:
                st.warning("⚠️ Please upload a PDF first.")
            else:
                try:
                    embeddings_manager = EmbeddingsManager()
                    with st.spinner("🔄 Creating embeddings..."):
                        msg = embeddings_manager.create_embeddings(st.session_state["temp_pdf_path"])
                        time.sleep(1)
                    st.success(msg)
                    if not st.session_state["chatbot_manager"]:
                        st.session_state["chatbot_manager"] = ChatbotManager()
                except Exception as e:
                    st.error(f"❌ {e}")

    # Chat Interface
    with col3:
        st.header("💬 Chat with Document")
        if not st.session_state["chatbot_manager"]:
            st.info("🤖 Please create embeddings first.")
        else:
            for msg in st.session_state["messages"]:
                st.chat_message(msg["role"]).markdown(msg["content"])
            if user_input := st.chat_input("Type your question..."):
                st.chat_message("user").markdown(user_input)
                st.session_state["messages"].append({"role": "user", "content": user_input})
                with st.spinner("🤖 Thinking..."):
                    try:
                        answer = st.session_state["chatbot_manager"].get_response(user_input)
                        time.sleep(1)
                    except Exception as e:
                        answer = f"⚠️ Error: {e}"
                st.chat_message("assistant").markdown(answer)
                st.session_state["messages"].append({"role": "assistant", "content": answer})

# ---------- Contact ----------
elif choice == "📧 Contact":
    st.title("📬 Contact Us")
    st.markdown("""
    💌 **Email:** [aianytime07@gmail.com](mailto:aianytime07@gmail.com)  
    🛠️ **GitHub:** [AIAnytime/Document-Buddy-App](https://github.com/AIAnytime/Document-Buddy-App)
    """)

# ---------- Footer ----------
st.markdown("---")
st.markdown("© 2025 Document Buddy App by AI Anytime. All rights reserved. 🛡️")
