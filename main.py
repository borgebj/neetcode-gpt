
import torch

from model.gpt import GPT
from data.vocab import Solution as Vocabulary
from train import Solution as Trainer
from generate import Solution as Generator


# Configuration
CONTEXT_LENGTH = 128
BATCH_SIZE = 32
EPOCHS = 60
BATCHES_PER_EPOCH = 100
LEARNING_RATE = 0.001

MODEL_DIM = 128
NUM_BLOCKS = 4
NUM_HEADS = 4

torch.manual_seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using: {device}")

if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")


# 1. Load training data
print("Loading dataset...")

with open("data/input.txt", "r", encoding="utf-8") as file:
    text = file.read()


# 2. Build vocabulary and encode text
vocab = Vocabulary()

stoi, itos = vocab.build_vocab(text)
encoded = vocab.encode(text, stoi)

data = torch.tensor(encoded, dtype=torch.long, device=device)

# Split dataset into training and validation
split_index = int(0.9 * len(data))

train_data = data[:split_index]
val_data = data[split_index:]

print(f"Training characters: {len(train_data):,}")
print(f"Validation characters: {len(val_data):,}")
print(f"Dataset characters: {len(text):,}")
print(f"Vocabulary size: {len(stoi)}")


# 3. Create GPT model
print("Creating GPT model...")

model = GPT(
    vocab_size=len(stoi),
    context_length=CONTEXT_LENGTH,
    model_dim=MODEL_DIM,
    num_blocks=NUM_BLOCKS,
    num_heads=NUM_HEADS
).to(device)


# 4. Train model
print("Training GPT...")

trainer = Trainer()

train_loss, val_loss = trainer.train(
    model=model,
    train_data=train_data,
    val_data=val_data,
    epochs=EPOCHS,
    context_length=CONTEXT_LENGTH,
    batch_size=BATCH_SIZE,
    lr=LEARNING_RATE,
    batches_per_epoch=BATCHES_PER_EPOCH
)

print(f"Training finished!")
print(f"Train loss: {train_loss:.4f}")
print(f"Validation loss: {val_loss:.4f}")


# 5. Save model weights
torch.save(model.state_dict(), "model.pth")
print("Model saved!")


# 6. Generate text
print("Generating text...")

model.eval()

generator = Generator()

context = train_data[:CONTEXT_LENGTH].unsqueeze(0)

generated_text = generator.generate(
    model=model,
    new_chars=500,
    context=context,
    context_length=CONTEXT_LENGTH,
    int_to_char=itos
)

print("\n--- GENERATED TEXT ---\n")
print(vocab.decode(context[0].tolist(), itos) + generated_text)
