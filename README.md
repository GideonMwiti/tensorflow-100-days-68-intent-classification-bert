# Project 68: Intent Classification with BERT

This project implements a **Conversational Intent Classification** model using a custom classification head on top of a pre-trained **BERT Tiny** model (`google/bert_uncased_L-2_H-128_A-2`) running on a TensorFlow backend.

Given user utterances, the system tokenizes the sequences, extracts the bidirectional context representation from the special `[CLS]` token, and classifies the inputs into 4 predefined intents: **Greeting**, **Booking**, **Question**, and **Goodbye**.

---

## 1. Concept & Mathematical Foundation

### A. The [CLS] Token Representation
BERT (Bidirectional Encoder Representations from Transformers) is designed to pre-train deep bidirectional representations. For sequence-level classification, the input representation begins with a special classification token `[CLS]`. 

Due to the self-attention mechanism in the Transformer blocks, the representation of the `[CLS]` token aggregates information across the entire sequence. The final hidden state vector corresponding to this token is denoted as:
$$h_{[CLS]} \in \mathbb{R}^{d_{model}}$$
where $d_{model}$ is the hidden dimension size (128 for BERT Tiny).

### B. Classification Dense Head & Softmax Probability
To predict the probabilities of the predefined intents, $h_{[CLS]}$ is projected to the class label space using a Dense output layer:
$$z = W h_{[CLS]} + b$$
where $W \in \mathbb{R}^{C \times d_{model}}$ and $b \in \mathbb{R}^{C}$ are the weights and biases of the dense head, and $C = 4$ is the number of classes. The probabilities are computed via the **Softmax** function:
$$P(\text{intent} = k \mid X) = \frac{\exp(z_k)}{\sum_{j=1}^{C} \exp(z_j)}$$

### C. Cross-Entropy Loss Optimization
The model is optimized using Sparse Categorical Cross-Entropy loss over the dataset of size $M$:
$$\mathcal{L} = -\frac{1}{M} \sum_{i=1}^{M} \log P(\text{intent} = y_i \mid X_i)$$
where $y_i \in \{0, \dots, C-1\}$ is the ground truth index for utterance $X_i$.

---

## 2. Pipeline Design

1. **Intents Dataset**: Defines a technical/conversational dataset with 20 training sentences and 8 test sentences.
2. **Tokenizer (`AutoTokenizer`)**: Tokenizes utterances to standard BERT subword tokens with truncation and padding up to `max_length=32`.
3. **Subclassed Keras Model (`BERTIntentClassifier`)**: Wraps the Hugging Face `TFBertModel` to extract the `[CLS]` pooler state, applies dropout (`0.2`), and projects to output logits. The BERT layers are frozen (`trainable = False`) to prevent catastrophic forgetting and accelerate training on CPU.
4. **Training Loop**: Compiles and trains the Dense head using the Adam optimizer (`learning_rate=3e-3`) for 30 epochs, reaching full training convergence.
5. **Evaluation**: Predicts classes on unseen test sentences, extracting class names and confidence probabilities.
6. **Matplotlib Visual Dashboard**: Renders:
   - **Intent Prediction Badges**: Displays test inputs inside cards styled with colors corresponding to their classified intent and confidence percentages.
   - **Metrics Summary Table**: Tabulates test queries, true classes, predicted classes, confidence, and correctness.
   - **Convergence Curves**: Plots training/validation loss and accuracy over epochs.
   - **Classifier Architecture Diagram**: Flowchart illustrating input parsing, BERT encoder blocks, `[CLS]` slicing, dropout regularization, and softmax classification.

---

## 3. How to Run

Execute the pipeline to run training, run test set evaluation, and save the dashboard:
```bash
python main.py
```

---

## Results

The pipeline classifies the test queries and saves the visual evaluation results:

![BERT Intent Classification Results](intent_results.png)
