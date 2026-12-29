
import re
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.metrics.pairwise import cosine_similarity


class HelpDeskRetriever:

    def __init__(
        self,
        dataset_path="dataset/customer_support/train.csv",
        threshold=0.50
    ):
        self.dataset_path = dataset_path
        self.threshold = threshold

        self.data = pd.read_csv(self.dataset_path)

        required_columns = {"question", "answer", "intent_id"}

        if not required_columns.issubset(self.data.columns):
            raise ValueError(
                f"Dataset must contain these columns: {required_columns}"
            )

        self.data = self.data.dropna(
            subset=["question", "answer", "intent_id"]
        ).reset_index(drop=True)

        self.data["question"] = self.data["question"].astype(str)
        self.data["answer"] = self.data["answer"].astype(str)
        self.data["intent_id"] = self.data["intent_id"].astype(str)

        self.questions = self.data["question"].tolist()

        # Hybrid TF-IDF: word features + character features
        self.vectorizer = FeatureUnion([
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    stop_words="english",
                    sublinear_tf=True
                )
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    sublinear_tf=True
                )
            )
        ])

        self.question_vectors = self.vectorizer.fit_transform(
            self.questions
        )

        print(
            f"HelpDesk Retriever loaded successfully. "
            f"Indexed questions: {len(self.questions)}"
        )

    # ----------------------------------
    # TEXT NORMALIZATION
    # ----------------------------------

    @staticmethod
    def normalize(text):

        text = str(text).lower()

        text = re.sub(r"[^\w\s]", " ", text)

        text = re.sub(r"\s+", " ", text).strip()

        # Remove consecutive duplicate words
        words = text.split()

        cleaned_words = []

        for word in words:
            if not cleaned_words or word != cleaned_words[-1]:
                cleaned_words.append(word)

        return " ".join(cleaned_words)

    # ----------------------------------
    # RETRIEVAL
    # ----------------------------------

    def search(self, user_question):

        normalized_question = self.normalize(user_question)

        query_words = set(normalized_question.split())

        # Find best TF-IDF match
        query_vector = self.vectorizer.transform(
            [user_question]
        )

        similarities = cosine_similarity(
            query_vector,
            self.question_vectors
        ).flatten()

        best_index = similarities.argmax()

        best_score = float(similarities[best_index])

        best_row = self.data.iloc[best_index]

        forced_intent = None

        # ----------------------------------
        # MISSING ORDER / MISSING REFUND
        # ----------------------------------

        if "missing" in query_words:

            if "order" in query_words or "orders" in query_words:
                forced_intent = "intent_002"

            elif "refund" in query_words:
                forced_intent = "intent_018"

        # ----------------------------------
        # ORDER TRACKING VS MISSING ORDERS
        # ----------------------------------

        elif "order" in query_words or "orders" in query_words:

            missing_order_phrases = [
                "cant find",
                "can t find",
                "cannot find",
                "unable to find",
                "cant locate",
                "can t locate",
                "cannot locate",
                "unable to locate",
                "lost order"
            ]

            if any(
                phrase in normalized_question
                for phrase in missing_order_phrases
            ):
                forced_intent = "intent_002"

            elif (
                "track" in query_words
                or "tracking" in query_words
                or "status" in query_words
                or "where is my order" in normalized_question
                or "where is my orders" in normalized_question
                or "where can i find my order" in normalized_question
                or "where can i find my orders" in normalized_question
                or "find my order" in normalized_question
                or "find my orders" in normalized_question
            ):
                forced_intent = "intent_000"

        # ----------------------------------
        # PACKAGE AND PARCEL TRACKING
        # ----------------------------------

        package_tracking_phrases = [
            "where is my package",
            "where is the package",
            "where my package is",
            "where is my parcel",
            "where is the parcel",
            "where my parcel is",
            "track my package",
            "track my parcel",
            "tracking my package",
            "tracking my parcel",
            "package status",
            "parcel status",
            "where is my shipment",
            "where is the shipment"
        ]

        damaged_keywords = {
            "damaged",
            "damage",
            "broken",
            "torn",
            "opened"
        }

        if (
            any(
                phrase in normalized_question
                for phrase in package_tracking_phrases
            )
            and not (query_words & damaged_keywords)
        ):
            forced_intent = "intent_000"

        # ----------------------------------
        # RETURN PICKUP
        # ----------------------------------

        if (
            "return" in query_words
            and (
                "pickup" in query_words
                or "collection" in query_words
                or "collect" in query_words
            )
        ):
            forced_intent = "intent_017"

        # ----------------------------------
        # GENERAL RETURN QUESTIONS
        # ----------------------------------

        elif "return" in query_words:

            general_return_phrases = [
                "how can i return",
                "how do i return",
                "how to return",
                "want to return",
                "wanna return",
                "return something",
                "return an item",
                "return a product",
                "return process"
            ]

            if (
                any(
                    phrase in normalized_question
                    for phrase in general_return_phrases
                )
                and "refund" not in query_words
                and "pickup" not in query_words
                and "collection" not in query_words
                and "collect" not in query_words
            ):
                forced_intent = "intent_019"

        # ----------------------------------
        # APPLY INTENT SAFEGUARD
        # ----------------------------------

        if forced_intent is not None:

            matching_rows = self.data[
                self.data["intent_id"] == forced_intent
            ]

            if not matching_rows.empty:

                matching_indices = matching_rows.index.tolist()

                best_forced_index = max(
                    matching_indices,
                    key=lambda index: similarities[index]
                )

                best_row = self.data.iloc[best_forced_index]

                best_score = float(
                    similarities[best_forced_index]
                )

                matched = True

            else:
                matched = best_score >= self.threshold

        else:
            matched = best_score >= self.threshold

        # ----------------------------------
        # RETURN SEARCH RESULT
        # ----------------------------------

        return {
            "question": user_question,
            "answer": best_row["answer"] if matched else None,
            "intent_id": best_row["intent_id"] if matched else None,
            "score": best_score,
            "matched": matched
        }

    # ----------------------------------
    # GET RESPONSE
    # ----------------------------------

    def get_response(self, user_question):

        result = self.search(user_question)

        if result["matched"]:
            return result["answer"]

        return None
