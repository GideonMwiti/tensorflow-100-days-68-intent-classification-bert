import os
# Suppress TensorFlow and tokenizers warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import time
import numpy as np
import tensorflow as tf
from transformers import AutoTokenizer, TFAutoModel
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches

# ------------------------------------------------------------------ #
# Constants & Model Choice
# ------------------------------------------------------------------ #
MODEL_NAME = "google/bert_uncased_L-2_H-128_A-2"  # 17MB Tiny BERT
INTENT_LABELS = ["greeting", "booking", "question", "goodbye"]

# ------------------------------------------------------------------ #
# Dataset Setup
# ------------------------------------------------------------------ #
TRAIN_DATA = [
    ("Hello there, how can I help you?", 0),
    ("Hi, good morning! Nice to meet you.", 0),
    ("Hey, is anyone available to chat?", 0),
    ("Good evening, how is it going?", 0),
    ("Greetings to everyone here.", 0),
    
    ("I would like to book a flight to London for tomorrow.", 1),
    ("Please make a reservation for a table of four tonight.", 1),
    ("Can I book a hotel room from Friday to Sunday?", 1),
    ("I want to reserve a seat on the morning train.", 1),
    ("Book me a taxi to the airport, please.", 1),
    
    ("What is the weather forecast for this weekend?", 2),
    ("Can you explain how this machine works?", 2),
    ("How do I reset my password on this website?", 2),
    ("Where is the nearest post office located?", 2),
    ("Why is the system response so slow today?", 2),
    
    ("Goodbye, talk to you later!", 3),
    ("Have a nice day, see you next week.", 3),
    ("I am leaving now, bye bye!", 3),
    ("See you soon, take care.", 3),
    ("Farewell and have a safe journey.", 3)
]

TEST_DATA = [
    ("Hello, is anyone home?", 0),
    ("Hey, good afternoon.", 0),
    ("Book me a room at the Hilton hotel.", 1),
    ("I need to reserve a table for two.", 1),
    ("Where is my order being shipped?", 2),
    ("How can I contact customer support?", 2),
    ("Bye, see you later tonight.", 3),
    ("Farewell my friend.", 3)
]

def prepare_data(data, tokenizer, max_len=32):
    texts = [item[0] for item in data]
    labels = np.array([item[1] for item in data])
    
    tokens = tokenizer(
        texts,
        padding='max_length',
        max_length=max_len,
        truncation=True,
        return_tensors='tf'
    )
    
    return [tokens['input_ids'], tokens['attention_mask']], labels

# ------------------------------------------------------------------ #
# Custom BERT Classification Architecture
# ------------------------------------------------------------------ #
class BERTIntentClassifier(tf.keras.Model):
    def __init__(self, model_name, num_classes=4, **kwargs):
        super().__init__(**kwargs)
        self.bert = TFAutoModel.from_pretrained(model_name, from_pt=True)
        # Freeze the pre-trained BERT layers
        self.bert.trainable = False
        self.dropout = tf.keras.layers.Dropout(0.2)
        self.classifier = tf.keras.layers.Dense(num_classes, activation='softmax', name="classifier")

    def call(self, inputs, training=False):
        input_ids, attention_mask = inputs
        # Pass training=False to keep BERT in inference mode
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask, training=False)
        cls_token = outputs.last_hidden_state[:, 0, :]
        x = self.dropout(cls_token, training=training)
        return self.classifier(x)

def main():
    print("====================================================")
    print("Project 68: Intent Classification with BERT")
    print("====================================================")

    # 1. Load Tokenizer & Encode Data
    print("Step 1: Loading pre-trained BERT tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    
    print("Step 2: Preparing and tokenizing train/test sets...")
    X_train, y_train = prepare_data(TRAIN_DATA, tokenizer)
    X_test, y_test = prepare_data(TEST_DATA, tokenizer)
    
    # 2. Build Model
    print("Step 3: Building custom BERT classifier...")
    model = BERTIntentClassifier(MODEL_NAME)
    # Build the model weights by running a dummy call
    _ = model([X_train[0][:1], X_train[1][:1]])
    model.summary()

    # 3. Train Model
    print("\nStep 4: Training BERT classifier for 30 epochs...")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=3e-3),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    start_time = time.time()
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),
        epochs=30,
        batch_size=4,
        verbose=1
    )
    training_duration = time.time() - start_time
    print(f"\n  Training completed in {training_duration:.2f}s.")

    # 4. Evaluation
    print("\nStep 5: Evaluating model on unseen test set...")
    inference_start = time.time()
    predictions = model.predict(X_test)
    inference_latency = (time.time() - inference_start) / len(TEST_DATA)
    
    predicted_classes = np.argmax(predictions, axis=1)
    test_accuracy = np.mean(predicted_classes == y_test) * 100
    print(f"  Test Set Accuracy: {test_accuracy:.2f}%")

    eval_results = []
    for idx, (text, true_label) in enumerate(TEST_DATA):
        pred_label = predicted_classes[idx]
        conf = predictions[idx][pred_label] * 100
        status = "CORRECT" if pred_label == true_label else "INCORRECT"
        eval_results.append({
            "text": text,
            "true_intent": INTENT_LABELS[true_label],
            "pred_intent": INTENT_LABELS[pred_label],
            "confidence": conf,
            "status": status
        })
        print(f"  Utterance: \"{text}\"")
        print(f"    -> Predicted: {INTENT_LABELS[pred_label]} ({conf:.1f}%) | {status}")

    # 5. Draw Results Dashboard
    print("\nStep 6: Generating evaluation dashboard...")
    fig = plt.figure(figsize=(16, 12))
    gs = gridspec.GridSpec(2, 2, hspace=0.35, wspace=0.30)

    # ── Panel 1: Highlighted Prediction Cards (Samples) ──
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.axis('off')
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 10)
    ax1.set_title("Intent Prediction Badges", fontsize=12, fontweight='bold', pad=15)
    
    ax1.add_patch(mpatches.Rectangle((0.2, 0.5), 9.6, 8.5, facecolor='#f8f9fa', edgecolor='#ced4da', linewidth=1.5))
    
    # Define badge colors for each intent
    colors = {
        "greeting": ("#e8f5e9", "#2e7d32", "#c8e6c9"),
        "booking": ("#e3f2fd", "#1565c0", "#bbdefb"),
        "question": ("#f3e5f5", "#6a1b9a", "#e1bee7"),
        "goodbye": ("#ffebee", "#c62828", "#ffcdd2")
    }
    
    y_pos = 6.4
    for item in eval_results[:3]:  # Render first 3 samples
        bg_col, text_col, border_col = colors[item["pred_intent"]]
        
        # Outer Card
        ax1.add_patch(mpatches.FancyBboxPatch(
            (0.5, y_pos), 9.0, 1.8, boxstyle="round,pad=0.08", facecolor='#ffffff', edgecolor='#cbd5e1', linewidth=1.0))
        
        # User prompt
        ax1.text(0.8, y_pos + 1.2, f"\"{item['text']}\"", fontsize=10.5, color='#1e293b', fontstyle='italic')
        
        # Intent Badge
        ax1.add_patch(mpatches.FancyBboxPatch(
            (0.8, y_pos + 0.3), 3.0, 0.6, boxstyle="round,pad=0.04", facecolor=bg_col, edgecolor=border_col, linewidth=1.0))
        ax1.text(2.3, y_pos + 0.5, item["pred_intent"].upper(), color=text_col, ha='center', va='center', fontsize=8.5, fontweight='bold')
        
        # Confidence Score
        ax1.text(4.2, y_pos + 0.5, f"Confidence: {item['confidence']:.1f}%", color='#475569', fontsize=9.5)
        
        # Status Label
        status_color = '#10b981' if item["status"] == "CORRECT" else '#ef4444'
        ax1.text(8.8, y_pos + 0.5, item["status"], color=status_color, fontsize=10, fontweight='bold', ha='right')
        
        y_pos -= 2.6

    # ── Panel 2: Table Summary of Intent Classifier ──
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axis('off')
    ax2.set_title("Classifier Evaluation Summary", fontsize=12, fontweight='bold', pad=15)
    
    table_data = []
    for idx, item in enumerate(eval_results):
        table_data.append([
            f"Test {idx+1}",
            item["text"][:28] + "..." if len(item["text"]) > 28 else item["text"],
            item["true_intent"],
            item["pred_intent"],
            f"{item['confidence']:.1f}%",
            item["status"]
        ])
        
    table = ax2.table(
        cellText=table_data,
        colLabels=["ID", "Utterance text", "True Intent", "Predicted Intent", "Conf %", "Status"],
        loc='center',
        cellLoc='center',
        colWidths=[0.10, 0.35, 0.18, 0.18, 0.16, 0.16]
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1.0, 2.5)
    
    # Color header row
    for col in range(6):
        table[(0, col)].set_facecolor('#2b3e50')
        table[(0, col)].get_text().set_color('white')
        table[(0, col)].get_text().set_weight('bold')

    # ── Panel 3: Training Metrics Curves ──
    ax3 = fig.add_subplot(gs[1, 0])
    epochs_range = np.arange(1, len(history.history['loss']) + 1)
    
    ax3.plot(epochs_range, history.history['loss'], label='Train Loss', color='#ef4444', linewidth=2.0)
    ax3.plot(epochs_range, history.history['val_loss'], label='Val Loss', color='#f59e0b', linewidth=2.0, linestyle='--')
    
    ax3_acc = ax3.twinx()
    ax3_acc.plot(epochs_range, history.history['accuracy'], label='Train Acc', color='#10b981', linewidth=2.0)
    ax3_acc.plot(epochs_range, history.history['val_accuracy'], label='Val Acc', color='#06b6d4', linewidth=2.0, linestyle='--')
    
    ax3.set_xlabel('Epochs', fontsize=10, fontweight='semibold')
    ax3.set_ylabel('Cross-Entropy Loss', color='#ef4444', fontsize=10, fontweight='bold')
    ax3_acc.set_ylabel('Accuracy', color='#10b981', fontsize=10, fontweight='bold')
    
    ax3.tick_params(axis='y', labelcolor='#ef4444')
    ax3_acc.tick_params(axis='y', labelcolor='#10b981')
    
    ax3.set_title('Training & Validation Convergence', fontsize=12, fontweight='bold', pad=12)
    ax3.grid(True, linestyle='--', alpha=0.3)
    
    # Combined legend
    lines = [ax3.get_lines()[0], ax3.get_lines()[1], ax3_acc.get_lines()[0], ax3_acc.get_lines()[1]]
    labels = [l.get_label() for l in lines]
    ax3.legend(lines, labels, loc='upper left')

    # ── Panel 4: BERT Intent Pipeline Diagram ──
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.axis('off')
    ax4.set_xlim(0, 10)
    ax4.set_ylim(0, 10)
    ax4.set_title("BERT Intent Classifier Architecture", fontsize=12, fontweight='bold')

    flow_boxes = [
        (5.0, 9.2, "User Utterance (Max Length = 32)", "Tokenized input: [CLS] hello book a flight... [SEP]", "#64748b"),
        (5.0, 7.2, "BERT Tiny Core (2-layer transformer)", "Processes sequences bidirectionally to get hidden states", "#3b82f6"),
        (5.0, 5.2, "[CLS] Slicing Header Output", "Extracts sequence representation vector (shape: 128)", "#8b5cf6"),
        (5.0, 3.2, "Dropout & Dense Projection", "FC layer with softmax projection (units: 4)", "#f59e0b"),
        (5.0, 1.2, "Intent Classification Output", "greeting | booking | question | goodbye", "#10b981")
    ]
    
    for x, y_coord, title, desc, color in flow_boxes:
        ax4.add_patch(mpatches.FancyBboxPatch(
            (x - 3.8, y_coord - 0.65), 7.6, 1.3,
            boxstyle="round,pad=0.08", facecolor=color, alpha=0.12, edgecolor=color, linewidth=2.0))
        ax4.text(x, y_coord + 0.18, title, ha='center', va='center', fontsize=9.5, color=color, fontweight='bold')
        ax4.text(x, y_coord - 0.32, desc, ha='center', va='center', fontsize=8, color='#334155')
        
        if y_coord > 2.0:
            ax4.annotate('', xy=(x, y_coord - 0.73), xytext=(x, y_coord - 1.48),
                         arrowprops=dict(arrowstyle="->", color="#cbd5e1", lw=2.0))

    fig.suptitle("Project 68: Intent Classification with BERT\n"
                 "Pre-trained Bidirectional Transformer (google/bert_uncased_L-2_H-128_A-2) | Text Sequence Classification",
                 fontsize=14, fontweight='bold', color='#1e293b', y=0.96)
                 
    output_filename = "intent_results.png"
    plt.savefig(output_filename, bbox_inches='tight', dpi=150)
    plt.close()
    
    print(f"\n[OK] Evaluation dashboard saved as '{output_filename}'")
    print("====================================================")

if __name__ == "__main__":
    main()
