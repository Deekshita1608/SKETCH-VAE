import streamlit as st
import requests
import base64
from PIL import Image
import io

st.set_page_config(page_title="Eyewitness Image Generator", layout="wide")

# -------------------- CSS --------------------
st.markdown("""
<style>
/* Chat bubbles */
.chat-container { max-width: 800px; margin: 0 auto; padding: 20px; }
.user-message { display: flex; justify-content: flex-end; margin-bottom: 15px; }
.bot-message { display: flex; justify-content: flex-start; margin-bottom: 15px; }
.message-bubble { max-width: 70%; padding: 12px 18px; border-radius: 20px; font-size: 14px; line-height: 1.4; word-wrap: break-word; }
.user-bubble { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; border-bottom-right-radius: 5px; box-shadow: 0 2px 8px rgba(102, 126, 234, 0.3); }
.bot-bubble { background: #f1f3f4; color: #333; border: 1px solid #e1e5e9; border-bottom-left-radius: 5px; box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1); }
.avatar { width: 35px; height: 35px; border-radius: 50%; margin: 0 10px; display: flex; align-items: center; justify-content: center; font-weight: bold; font-size: 14px; flex-shrink: 0; }
.user-avatar { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; order: 2; }
.bot-avatar { background: linear-gradient(135deg, #84fab0 0%, #8fd3f4 100%); color: white; }
.image-container { margin-top: 10px; max-width: 300px; }
.image-container img { border-radius: 12px; box-shadow: 0 4px 12px rgba(0,0,0,0.15); max-width: 300px; height: auto; }
.typing-indicator { display: flex; align-items: center; padding: 12px 18px; background: #f1f3f4; border-radius: 20px; border-bottom-left-radius: 5px; margin-bottom: 15px; max-width: 70%; box-shadow: 0 2px 8px rgba(0,0,0,0.1); }
.typing-dots { display: flex; gap: 4px; }
.typing-dot { width: 8px; height: 8px; border-radius: 50%; background: #999; animation: typing 1.4s infinite ease-in-out; }
.typing-dot:nth-child(1) { animation-delay: -0.32s; }
.typing-dot:nth-child(2) { animation-delay: -0.16s; }
@keyframes typing { 0%,80%,100% { transform: scale(0.8); opacity: 0.5; } 40% { transform: scale(1); opacity: 1; } }
.title { text-align: center; color: #333; margin-bottom: 30px; font-size: 2.5em; font-weight: 700; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text; }
.subtitle { text-align: center; color: #666; margin-bottom: 40px; font-size: 1.1em; }
.stTextInput > div > div > input { border-radius: 25px; border: 2px solid #e1e5e9; padding: 12px 20px; font-size: 14px; }
.stTextInput > div > div > input:focus { border-color: #667eea; box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1); }
</style>
""", unsafe_allow_html=True)

# -------------------- Session State --------------------
if "history" not in st.session_state:
    st.session_state.history = []
if "is_generating" not in st.session_state:
    st.session_state.is_generating = False

# -------------------- Title --------------------
st.markdown('<h1 class="title">🕵️ Eyewitness Image Generator</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Describe a suspect and I\'ll generate a visual representation</p>', unsafe_allow_html=True)
# -------------------- Clear Conversation Button --------------------
col1, col2, col3 = st.columns([3, 1, 3])
with col2:
    if st.button("🧹 Clear Conversation", use_container_width=True):
        try:
            # Clear backend conversation_history
            requests.post("http://127.0.0.1:5001/clear_history", timeout=5)
        except Exception as e:
            st.warning(f"Couldn't clear backend history: {e}")
        # Clear frontend session
        st.session_state.history = []
        st.session_state.is_generating = False
        st.rerun()

# -------------------- Chat container --------------------
st.markdown('<div class="chat-container">', unsafe_allow_html=True)

# Display previous chat messages
for chat in st.session_state.history:
    if chat["role"] == "user":
        st.markdown(f"""
        <div class="user-message">
            <div class="message-bubble user-bubble">{chat['text']}</div>
            <div class="avatar user-avatar">👤</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="bot-message">
            <div class="avatar bot-avatar">🤖</div>
            <div class="message-bubble bot-bubble">{chat['text']}</div>
        </div>
        """, unsafe_allow_html=True)
        
        # Display bot image if present
        if "images" in chat and chat["images"]:
            try:
                img_data = base64.b64decode(chat["images"]['upscaled'])
                img = Image.open(io.BytesIO(img_data))
                st.markdown('<div class="bot-message"><div class="avatar bot-avatar">🖼️</div><div class="image-container">', unsafe_allow_html=True)
                st.image(img, width=300)
                st.markdown('</div></div>', unsafe_allow_html=True)
            except Exception as e:
                st.error(f"Error displaying image: {e}")

# Typing indicator
if st.session_state.is_generating:
    st.markdown("""
    <div class="bot-message">
        <div class="avatar bot-avatar">🤖</div>
        <div class="typing-indicator">
            <span style="margin-right: 8px;">Generating image</span>
            <div class="typing-dots">
                <div class="typing-dot"></div>
                <div class="typing-dot"></div>
                <div class="typing-dot"></div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)

# -------------------- Chat input --------------------
user_input = st.chat_input(
    placeholder="Describe the suspect (e.g., tall man with brown hair...)",
    key="user_input"
)

if user_input and not st.session_state.is_generating:
    # Add user message
    st.session_state.history.append({"role": "user", "text": user_input})
    st.session_state.is_generating = True
    st.rerun()

# -------------------- Generate bot response --------------------
if st.session_state.is_generating:
    try:
        response = requests.post(
                "http://127.0.0.1:5001/generate",
                json={"text": st.session_state.history[-1]["text"]},
                timeout=120
            ).json()

        if "error" in response:
            bot_message = {"role": "bot", "text": f"❌ Error: {response['error']}"}
        else:
            bot_message = {
                "role": "bot",
                "text": "✅ Generated suspect image based on your description!",
                "images": response["images"]
            }

        st.session_state.history.append(bot_message)
        st.session_state.is_generating = False
        st.rerun()

    except requests.exceptions.Timeout:
        st.session_state.history.append({"role": "bot", "text": "⏱️ Request timed out. Please try again."})
        st.session_state.is_generating = False
        st.rerun()
    except Exception as e:
        st.session_state.history.append({"role": "bot", "text": f"❌ Error: {str(e)}"})
        st.session_state.is_generating = False
        st.rerun()
