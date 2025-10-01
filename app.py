from dotenv import load_dotenv
load_dotenv()

import streamlit as st
import os
import google.generativeai as genai
import time
from datetime import datetime
from PIL import Image
import io

# Configure Gemini
api_key = os.getenv("GOOGLE_API_KEY")
genai.configure(api_key=api_key)

class SmartGeminiChat:
    def __init__(self):
        self.working_models = [
            'models/gemini-2.5-flash',
            'models/gemini-2.0-flash',
            'models/gemini-2.0-flash-thinking-exp',
            'models/gemini-2.5-flash-lite-preview-06-17',
        ]
        self.current_model_index = 0
        self.rate_limited_models = set()
    
    def get_response(self, prompt=None, image=None, max_retries=3):
        """Get response with intelligent model rotation - supports text, image, or both"""
        
        for attempt in range(max_retries):
            # Get next available model
            model_name = self.get_next_available_model()
            if not model_name:
                return "❌ All models are currently rate limited. Please wait a few minutes.", None
            
            try:
                model = genai.GenerativeModel(model_name)
                
                if image and prompt:
                    # Both image and text
                    response = model.generate_content([prompt, image])
                elif image:
                    # Image only
                    response = model.generate_content(image)
                elif prompt:
                    # Text only
                    response = model.generate_content(prompt)
                else:
                    return "❌ Please provide either text, image, or both.", None
                
                return response.text, model_name.split('/')[-1]
                
            except Exception as e:
                error_msg = str(e)
                
                if "429" in error_msg or "quota" in error_msg.lower():
                    self.rate_limited_models.add(model_name)
                    wait_time = 5
                    if attempt < max_retries - 1:
                        time.sleep(wait_time)
                    continue
                else:
                    continue
        
        return "❌ Failed after multiple retries. Please try again in a few minutes.", None
    
    def get_next_available_model(self):
        """Get the next available model that's not rate limited"""
        available_models = [model for model in self.working_models if model not in self.rate_limited_models]
        
        if not available_models:
            return None
        
        self.current_model_index = (self.current_model_index + 1) % len(available_models)
        return available_models[self.current_model_index]

# Initialize the chat system
chat_system = SmartGeminiChat()

# Streamlit App Configuration
st.set_page_config(
    page_title="Gemini Chat with Images", 
    page_icon="🖼️",
    layout="wide"
)

# Initialize session state
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

if 'current_chat' not in st.session_state:
    st.session_state.current_chat = []

if 'uploaded_image' not in st.session_state:
    st.session_state.uploaded_image = None

# Sidebar for Chat History
with st.sidebar:
    st.title("💬 Chat History")
    st.markdown("---")
    
    # Clear chat button
    if st.button("🗑️ Clear Current Chat", use_container_width=True):
        st.session_state.current_chat = []
        st.session_state.uploaded_image = None
        st.rerun()
    
    # New Chat button
    if st.button("🆕 New Chat", use_container_width=True):
        # Save current chat if it has messages
        if len(st.session_state.current_chat) > 0:
            # Check if this chat is already saved
            current_chat_exists = False
            for chat in st.session_state.chat_history:
                if chat['messages'] == st.session_state.current_chat:
                    current_chat_exists = True
                    break
            
            if not current_chat_exists:
                st.session_state.chat_history.append({
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
                    "messages": st.session_state.current_chat.copy()
                })
        
        # Start new chat
        st.session_state.current_chat = []
        st.session_state.uploaded_image = None
        st.rerun()
    
    # Show chat history
    if st.session_state.chat_history:
        st.subheader("Previous Chats")
        for i, chat in enumerate(st.session_state.chat_history):
            chat_title = "Untitled"
            if chat['messages']:
                # Get first user message as title
                for msg in chat['messages']:
                    if msg["role"] == "user":
                        if "content" in msg and msg["content"]:
                            chat_title = msg["content"][:30] + "..." if len(msg["content"]) > 30 else msg["content"]
                        break
            
            if st.button(f"💬 {chat_title}", key=f"chat_{i}", use_container_width=True):
                st.session_state.current_chat = chat['messages']
                st.session_state.uploaded_image = None
                st.rerun()
    else:
        st.info("No previous chats yet")
    
    st.markdown("---")
    st.markdown("### 📊 Stats")
    st.write(f"Total Chats: {len(st.session_state.chat_history)}")
    st.write(f"Current Messages: {len(st.session_state.current_chat)}")

# Main Chat Area
st.title(" Chat with Image Support")
st.markdown("Ask questions with text, images, or both!")

# Image upload section
st.subheader("📷 Upload Image (Optional)")
uploaded_file = st.file_uploader(
    "Choose an image...", 
    type=['jpg', 'jpeg', 'png', 'webp'],
    key="image_uploader"
)

if uploaded_file is not None:
    # Read and display the image
    image = Image.open(uploaded_file)
    st.session_state.uploaded_image = image
    
    st.image(image, caption="Uploaded Image", use_column_width=True)
    
    # Option to remove image
    if st.button("❌ Remove Image"):
        st.session_state.uploaded_image = None
        st.rerun()
else:
    st.session_state.uploaded_image = None

# Display current chat messages
st.subheader("💬 Conversation")
chat_container = st.container()

with chat_container:
    for message in st.session_state.current_chat:
        if message["role"] == "user":
            with st.chat_message("user"):
                if "image" in message and message["image"]:
                    st.image(message["image"], caption="Uploaded Image", width=300)
                if "content" in message and message["content"]:
                    st.write(message["content"])
        else:
            with st.chat_message("assistant"):
                st.write(message["content"])
                if "model" in message:
                    st.caption(f"Model: {message['model']}")

# Chat input
st.subheader("💭 Your Question")
input_text = st.text_area(
    "Enter your question about the image or anything else:",
    height=100,
    placeholder="Describe what you see in the image, ask a question, or just type a regular question...",
    key="text_input"
)

# Generate response button
col1, col2 = st.columns([1, 1])
with col1:
    if st.button("🚀 Generate Response", use_container_width=True):
        if input_text.strip() or st.session_state.uploaded_image:
            # Prepare the message for chat history
            user_message = {
                "role": "user", 
                "content": input_text if input_text.strip() else "",
                "timestamp": datetime.now().strftime("%H:%M:%S")
            }
            
            # Add image to message if available
            if st.session_state.uploaded_image:
                user_message["image"] = st.session_state.uploaded_image
            
            # Add user message to current chat
            st.session_state.current_chat.append(user_message)
            
            # Generate response
            with st.spinner("Analyzing and generating response..."):
                response, model_used = chat_system.get_response(
                    prompt=input_text if input_text.strip() else None,
                    image=st.session_state.uploaded_image
                )
            
            # Add assistant response to chat
            st.session_state.current_chat.append({
                "role": "assistant", 
                "content": response,
                "model": model_used,
                "timestamp": datetime.now().strftime("%H:%M:%S")
            })
            
            # Auto-save chat to history if it's new
            if len(st.session_state.current_chat) >= 2:  # At least one exchange
                current_chat_exists = False
                for chat in st.session_state.chat_history:
                    if chat['messages'] == st.session_state.current_chat:
                        current_chat_exists = True
                        break
                
                if not current_chat_exists:
                    st.session_state.chat_history.append({
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
                        "messages": st.session_state.current_chat.copy()
                    })
            
            st.rerun()
        else:
            st.warning("Please provide either text, an image, or both!")

with col2:
    if st.button("🔄 Clear Input", use_container_width=True):
        st.session_state.uploaded_image = None
        st.rerun()



# Footer
st.markdown("---")
st.caption("💡 You can: 1) Ask text questions only, 2) Upload an image only, or 3) Combine both for detailed analysis!")