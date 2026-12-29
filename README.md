# HelpDesk AI
### Intelligent Customer Support Chatbot Using Seq2Seq, LSTM, Attention and Hybrid TF-IDF Retrieval

## 1. Project Overview

HelpDesk AI is an intelligent customer-support chatbot developed using Python and PyTorch. It is designed to understand customer queries and provide relevant responses across common e-commerce support categories.

The system combines a deep-learning-based Sequence-to-Sequence (Seq2Seq) model with an information-retrieval system to improve response relevance.

It also includes a Streamlit-based graphical user interface for interactive conversations.

## 2. Project Objectives

- Develop an automated customer-support chatbot.
- Implement an Encoder–Decoder architecture using LSTM.
- Integrate an Attention mechanism.
- Implement a hybrid TF-IDF retrieval system.
- Combine retrieval and generative response systems.
- Build an interactive web-based chatbot interface.
- Evaluate model performance using validation and test datasets.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| PyTorch | Deep learning framework |
| LSTM | Sequence modelling |
| Bahdanau Attention | Attention mechanism |
| Scikit-learn | TF-IDF and cosine similarity |
| Pandas | Dataset processing |
| NumPy | Numerical operations |
| Streamlit | Graphical user interface |

## 4. System Architecture

HelpDesk AI uses a hybrid response-generation approach.

### A. Conversation Handler
Handles greetings, farewells, acknowledgements and other basic conversational messages.

### B. Scope Handler
Identifies questions outside the supported customer-service domain and provides an appropriate fallback response.

### C. Retrieval-Based System
Uses a hybrid TF-IDF approach combining word-level and character-level features.

Cosine similarity identifies the most relevant customer-support question from the training dataset.

### D. Seq2Seq Model
Uses an Encoder–Decoder architecture with LSTM and Attention.

- Encoder: Processes the input sequence.
- Attention: Helps the decoder focus on relevant encoder outputs.
- Decoder: Generates the response sequence.

### E. Response Integration
The system prioritizes retrieval-based responses when a suitable match is found. Otherwise, it uses the Seq2Seq model as a fallback.

## 5. Dataset

The customer-support dataset contains 80 customer-support intents across categories such as:

- Orders and deliveries
- Returns and refunds
- Payments
- Account management
- Product information
- Customer complaints
- Website and application issues

Dataset split:

| Dataset | Examples |
|---|---:|
| Training | 640 |
| Validation | 80 |
| Testing | 80 |
| Total | 800 |

The vocabulary contains 380 tokens, including special tokens used for sequence processing.

## 6. Project Structure

```text
Chatbot/
│
├── app.py
├── test_chat.py
├── create_dataset.py
├── customer_support.csv
├── requirements.txt
│
├── dataset/
│   └── customer_support/
│
├── models/
│   └── customer_support/
│       └── best_model_v2.pth
│
├── src/
│   ├── attention.py
│   ├── build_vocab.py
│   ├── chat.py
│   ├── check_customer_support_encoding.py
│   ├── check_dataset.py
│   ├── customer_support_dataset.py
│   ├── customer_support_vocab.py
│   ├── dataset.py
│   ├── decoder.py
│   ├── encoder.py
│   ├── encode_customer_support.py
│   ├── encode_data.py
│   ├── inference.py
│   ├── preprocessing.py
│   ├── retrieval.py
│   ├── seq2seq.py
│   ├── train.py
│   └── train_customer_support.py
│
├── evaluate_test.py
├── evaluate_validation.py
├── evaluate_retrieval.py
├── evaluate_retrieval_test.py
│
├── test_predictions.csv
├── validation_predictions.csv
└── retrieval_validation_results.csv
```

Additional diagnostic and inspection scripts are maintained in the project root.

## 7. Installation and Setup

### Step 1: Clone or download the project

Open the project directory in VS Code.

### Step 2: Create a virtual environment

```bash
python -m venv venv
```

### Step 3: Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 4: Install dependencies

```bash
pip install -r requirements.txt
```

## 8. Running the Application

### Graphical Interface

Run:

```bash
streamlit run app.py
```

The application will open in your default web browser.

### Terminal Interface

Run:

```bash
python test_chat.py
```

Type `exit` to close the chatbot.

## 9. Model Evaluation

The Seq2Seq model was evaluated on separate validation and test datasets.

### Seq2Seq Results

| Metric | Result |
|---|---:|
| Test Accuracy | 98.75% |
| Validation Accuracy | 98.75% |
| Correct Test Predictions | 79/80 |
| Correct Validation Predictions | 79/80 |

### Retrieval Results

| Metric | Validation | Test |
|---|---:|---:|
| Correct predictions | 80/80 | 80/80 |
| Accuracy | 100% | 100% |
| Coverage at threshold 0.50 | 100% | 100% |

These results represent performance on the prepared evaluation datasets and do not guarantee equivalent accuracy on arbitrary real-world customer messages.

## 10. Limitations

- The chatbot supports a predefined set of customer-support intents.
- The scope handler uses keyword-based rules.
- The retrieval system depends on similarity matching and predefined intent safeguards.
- The chatbot does not connect to a live e-commerce order database.
- It cannot independently perform transactions, process refunds or modify customer accounts.
- Performance on unseen customer queries may differ from the reported evaluation results.

## 11. Future Improvements

- Introduce more diverse real-world customer queries.
- Improve out-of-domain query detection.
- Explore more advanced intent classification.
- Improve response generation and contextual understanding.
- Integrate secure APIs for live order tracking.
- Add conversation memory and customer-session management.
- Deploy the application on a cloud platform.

## 12. Conclusion

HelpDesk AI demonstrates the integration of deep learning and information retrieval for automated customer support.

By combining an LSTM-based Seq2Seq architecture with Attention and hybrid TF-IDF retrieval, the project provides a foundation for an intelligent customer-service chatbot.

The project also demonstrates practical skills in dataset preprocessing, neural-network development, model evaluation, information retrieval and application development.

---

**Project:** HelpDesk AI  
**Framework:** PyTorch  
**Interface:** Streamlit  
**Language:** Python
