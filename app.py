
import streamlit as st

from src.inference import HelpDeskBot
from src.retrieval import HelpDeskRetriever


# -----------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------

st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="💬",
    layout="centered"
)


# -----------------------------------------
# CUSTOM CSS
# -----------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #0B1120;
    color: #E5E7EB;
}

header {
    visibility: hidden;
}

.block-container {
    max-width: 850px;
    padding-top: 2rem;
}

.main-title {
    text-align: center;
    font-size: 36px;
    font-weight: 700;
    color: #38BDF8;
}

.subtitle {
    text-align: center;
    color: #94A3B8;
    margin-bottom: 30px;
}

.stChatMessage {
    border-radius: 15px;
    padding: 12px;
}

div[data-testid="stChatInput"] {
    border: 1px solid #334155;
    border-radius: 12px;
}

.status {
    text-align: center;
    color: #22C55E;
    font-size: 14px;
}

</style>
""", unsafe_allow_html=True)


# -----------------------------------------
# LOAD AI MODELS
# -----------------------------------------

@st.cache_resource
def load_models():

    bot = HelpDeskBot()
    retriever = HelpDeskRetriever()

    return bot, retriever


# -----------------------------------------
# HEADER
# -----------------------------------------

st.markdown(
    '<div class="main-title">HELPDESK AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Intelligent Customer Support Assistant'
    '</div>',
    unsafe_allow_html=True
)


# -----------------------------------------
# INITIALIZE SESSION
# -----------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hello! Welcome to HelpDesk AI. "
                "How can I assist you today?"
            )
        }
    ]


# -----------------------------------------
# LOAD MODELS
# -----------------------------------------

try:

    with st.spinner("Initializing HelpDesk AI..."):
        bot, retriever = load_models()

    st.markdown(
        '<div class="status">● AI Systems Online</div>',
        unsafe_allow_html=True
    )

except Exception as error:

    st.error(f"Unable to initialize HelpDesk AI: {error}")
    st.stop()


# -----------------------------------------
# SPECIAL MESSAGE HANDLING
# -----------------------------------------

def normalize(text):
    return " ".join(text.lower().strip().split())


def handle_special_message(message):

    text = normalize(message)

    if text in {"hello", "hi", "hey", "good morning",
                "good afternoon", "good evening"}:

        return "Hello! How can I assist you today?"

    if text in {"bye", "goodbye", "see you"}:

        return "Thank you for contacting HelpDesk AI. Have a great day!"

    if text in {"thanks", "thank you", "thank you so much"}:

        return "You're welcome! Is there anything else I can help you with?"

    if text in {"how are you", "how are you doing"}:

        return "I'm ready to help! What can I assist you with today?"

    if text in {"help", "i need help", "can you help me"}:

        return (
            "I can help with orders, deliveries, returns, refunds, "
            "payments, accounts, products and technical issues."
        )

    return None


# -----------------------------------------
# SUPPORT SCOPE
# -----------------------------------------

SUPPORT_KEYWORDS = {
    "order", "orders", "tracking", "track", "delivery",
    "delivered", "shipment", "shipping", "package",
    "parcel", "dispatch", "address", "return", "returns",
    "refund", "refunded", "exchange", "cancel",
    "cancellation", "pickup", "eligibility", "payment",
    "payments", "paid", "charge", "charges", "invoice",
    "receipt", "billing", "cash", "cod", "discount",
    "account", "password", "login", "logged", "email",
    "phone", "verification", "code", "locked", "profile",
    "product", "products", "item", "items", "warranty",
    "reviews", "review", "size", "colour", "color",
    "availability", "compatibility", "complaint",
    "complaints", "feedback", "service", "support",
    "experience", "damaged", "missing", "wrong",
    "incorrect", "website", "webpage", "app",
    "application", "checkout", "cart", "loading",
    "crashing", "error", "notification", "search", "page"
}


def is_support_related(message):

    import re

    words = set(re.findall(r"\b\w+\b", message.lower()))

    return bool(words.intersection(SUPPORT_KEYWORDS))


# -----------------------------------------
# DISPLAY CHAT HISTORY
# -----------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("source"):
            st.caption(f"Response engine: {message['source']}")


# -----------------------------------------
# CLEAR CHAT
# -----------------------------------------

if st.button("Clear Conversation"):

    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello! How can I help you today?"
        }
    ]

    st.rerun()


# -----------------------------------------
# CHAT INPUT
# -----------------------------------------

user_input = st.chat_input("Type your customer-support question...")


if user_input:

    # Display user message
    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_input
        }
    )

    with st.chat_message("user"):
        st.markdown(user_input)

    response = None
    source = None

    # Generate assistant response
    with st.chat_message("assistant"):

        with st.spinner("HelpDesk AI is thinking..."):

            try:

                # 1. Special messages
                response = handle_special_message(user_input)

                if response is not None:

                    source = "Conversation Handler"

                # 2. Scope check
                elif not is_support_related(user_input):

                    response = (
                        "I'm designed to assist with customer-support "
                        "questions about orders, deliveries, returns, "
                        "payments, accounts, products and technical issues. "
                        "Could you ask me something related to these topics?"
                    )

                    source = "Scope Handler"

                # 3. Retrieval
                else:

                    response = retriever.get_response(user_input)

                    if response:

                        source = "TF-IDF Retrieval"

                    # 4. Seq2Seq fallback
                    else:

                        response = bot.generate_response(user_input)

                        source = "Seq2Seq Model"

                if not response or not response.strip():

                    response = (
                        "I'm sorry, I couldn't generate a useful response. "
                        "Could you rephrase your question?"
                    )

                st.markdown(response)
                st.caption(f"Response engine: {source}")

            except Exception as error:

                response = (
                    "Something went wrong while processing your question. "
                    "Please try again."
                )

                source = "Error Handler"

                st.error(str(error))
                st.markdown(response)

    # Save response
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response,
            "source": source
        }
    )
