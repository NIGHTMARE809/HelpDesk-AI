
import re

from src.inference import HelpDeskBot
from src.retrieval import HelpDeskRetriever


SUPPORT_KEYWORDS = {
    # Orders and delivery
    "order", "orders", "tracking", "track", "delivery",
    "delivered", "shipment", "shipping", "package",
    "parcel", "dispatch", "address",

    # Returns and refunds
    "return", "returns", "refund", "refunded",
    "exchange", "cancel", "cancellation", "pickup",
    "eligibility",

    # Payments
    "payment", "payments", "paid", "charge",
    "charges", "invoice", "receipt", "billing",
    "cash", "cod", "discount",

    # Accounts
    "account", "password", "login", "logged",
    "email", "phone", "verification", "code",
    "locked", "profile",

    # Products
    "product", "products", "item", "items",
    "warranty", "reviews", "review", "size",
    "colour", "color", "availability", "compatibility",

    # Complaints and support
    "complaint", "complaints", "feedback",
    "service", "support", "experience",
    "damaged", "missing", "wrong", "incorrect",

    # Website and app
    "website", "webpage", "app", "application",
    "checkout", "cart", "loading", "crashing",
    "error", "notification", "search", "page"
}


def normalize(text):
    text = text.lower().strip()
    text = re.sub(r"^[^\w]+|[^\w]+$", "", text)
    text = re.sub(r"\s+", " ", text)
    return text


def is_support_related(message):
    words = set(re.findall(r"\b\w+\b", message.lower()))
    return bool(words.intersection(SUPPORT_KEYWORDS))


def handle_special_message(message):

    text = normalize(message)

    greetings = {
        "hello", "hi", "hey",
        "good morning", "good afternoon",
        "good evening"
    }

    farewells = {
        "bye", "goodbye", "good bye",
        "see you", "exit", "quit"
    }

    if text in greetings:
        return (
            "Hello! Welcome to HelpDesk AI. "
            "How can I assist you with your order, "
            "account, payment or shopping experience?"
        )

    if text in farewells:
        return (
            "Thank you for contacting HelpDesk AI. "
            "Have a great day!"
        )

    if text in {
        "thanks", "thank you", "thank you so much"
    }:
        return "You're welcome! Is there anything else I can help you with?"

    if text in {"how are you", "how are you doing"}:
        return "I'm ready to help! What can I assist you with today?"

    if text in {"help", "i need help", "can you help me"}:
        return (
            "Of course! I can help with orders, deliveries, returns, "
            "refunds, payments, accounts and technical issues. "
            "What would you like assistance with?"
        )

    if text in {
        "okay", "ok", "achcha", "accha",
        "alright", "cool", "damn"
    }:
        return "Alright! Let me know if you need help with anything."

    if text in {
        "are you a brother or sister",
        "are you brother or sister"
    }:
        return (
            "I'm an AI customer-support assistant, "
            "so I'm neither a brother nor a sister. "
            "I'm here to help with your queries!"
        )

    return None


def main():

    print("=" * 55)
    print("                 HELPDESK AI")
    print("           CUSTOMER SUPPORT CHATBOT")
    print("=" * 55)

    print("\nInitializing chatbot...\n")

    # Load the trained Seq2Seq model
    bot = HelpDeskBot()

    # Load the TF-IDF retrieval engine
    retriever = HelpDeskRetriever()

    print("\nBoth response engines loaded successfully!")
    print("HelpDesk AI is ready!")
    print("Type 'exit' to close the chatbot.\n")

    while True:

        try:
            user_input = input("You: ").strip()

            if not user_input:
                print("HelpDesk AI: Please enter a message.\n")
                continue

            # 1. Handle greetings and special messages
            special_response = handle_special_message(user_input)

            if special_response is not None:

                print(f"\nHelpDesk AI: {special_response}\n")

                if normalize(user_input) in {
                    "bye", "goodbye", "see you", "exit", "quit"
                }:
                    break

                continue

            # 2. Check whether the question is in scope
            if not is_support_related(user_input):

                print(
                    "\nHelpDesk AI: I'm designed to assist with "
                    "customer-support questions about orders, deliveries, "
                    "returns, payments, accounts, products and technical "
                    "issues. Could you ask me something related to these topics?\n"
                )

                continue

            print("\nHelpDesk AI is thinking...")

            # 3. Try retrieval first
            response = retriever.get_response(user_input)

            if response is not None and response.strip():

                source = "Retrieval"

            else:

                # 4. Use Seq2Seq if retrieval confidence is low
                response = bot.generate_response(user_input)

                source = "Seq2Seq"

            # 5. Handle empty responses
            if not response or not response.strip():

                response = (
                    "I'm sorry, I couldn't generate a useful response. "
                    "Could you rephrase your question?"
                )

            print(f"\nHelpDesk AI [{source}]: {response}\n")

        except KeyboardInterrupt:

            print("\n\nHelpDesk AI: Session ended. Goodbye!")
            break

        except Exception as error:

            print("\nHelpDesk AI: Something went wrong.")
            print("Please try again.")
            print("Technical details:", error)
            print()


if __name__ == "__main__":
    main()
