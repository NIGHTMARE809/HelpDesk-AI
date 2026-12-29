
from src.inference import HelpDeskBot


def main():

    print("=" * 45)
    print("       HELPDESK AI")
    print("   CUSTOMER SUPPORT ASSISTANT")
    print("=" * 45)

    try:
        bot = HelpDeskBot()

    except Exception as error:
        print("\nCould not start HelpDesk AI.")
        print("Error:", error)
        return

    print("Type 'exit' to end the conversation.")
    print("-" * 45)

    while True:

        user_input = input("\nYou: ").strip()

        if user_input.lower() in ["exit", "quit", "bye"]:
            print("\nHelpDesk AI: Thank you for contacting us. Goodbye!")
            break

        if not user_input:
            continue

        try:
            response = bot.generate_response(user_input)

            print("\nHelpDesk AI:", response)

        except Exception as error:
            print("\nHelpDesk AI: Something went wrong.")
            print("Error:", error)


if __name__ == "__main__":
    main()
