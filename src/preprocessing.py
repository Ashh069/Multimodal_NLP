"""Phase 3 preprocessing config. Generated from train-only statistics."""
from torchvision import transforms
from transformers import AutoTokenizer
SEED = 42
TEXT_MODEL = "distilbert-base-uncased"
MAX_LEN = 48   # 99th pct of train token lengths, rounded up to x16
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
LABELS = {0: "REAL", 1: "FAKE"}  # label = 1 - 2_way_label

def get_tokenizer():
    return AutoTokenizer.from_pretrained(TEXT_MODEL)

def tokenize(tok, texts):
    return tok(list(texts), padding="max_length", truncation=True, max_length=MAX_LEN, return_tensors="pt")

train_tf = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.1, 0.1, 0.1),
    transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
eval_tf = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224),
    transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
