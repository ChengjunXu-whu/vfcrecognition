import torch
import torch.nn as nn
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
import os
from tqdm import tqdm
from sklearn.metrics import classification_report, accuracy_score

# 导入模型定义
try:
    from ms_darnet import MSDARNet
except ImportError:
    print("[Error] 'ms_darnet.py' not found.")
    exit(1)

# ================= 配置 =================
DATA_DIR = r"./datasets" 
MODEL_PATH = "best_ms_darnet.pth" 
BATCH_SIZE = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    print(f"{'='*20} MS-DARNet Full Evaluation {'='*20}")
    
    if not os.path.exists(DATA_DIR):
        print(f"Dataset missing: {DATA_DIR}")
        return
    if not os.path.exists(MODEL_PATH):
        print(f"Weights missing: {MODEL_PATH}. Please train first.")
        return

    # Data
    data_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    print("Scanning dataset...")
    dataset = datasets.ImageFolder(root=DATA_DIR, transform=data_transform)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    class_names = dataset.classes
    num_classes = len(class_names)

    # Model
    print(f"Loading model (Classes={num_classes})...")
    model = MSDARNet(num_classes=num_classes)
    
    try:
        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
        model.load_state_dict(checkpoint, strict=True)
        print("Weights loaded successfully.")
    except Exception as e:
        print(f"\n[Error] Weight mismatch: {e}")
        return

    model = model.to(DEVICE)
    model.eval() 

    # Predict
    all_preds = []
    all_labels = []

    print("Predicting...")
    with torch.no_grad():
        for inputs, labels in tqdm(dataloader):
            inputs = inputs.to(DEVICE)
            outputs = model(inputs)
            preds = outputs.argmax(1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    # Report
    print(f"\n{'='*20} Classification Report {'='*20}")
    
    overall_acc = accuracy_score(all_labels, all_preds)
    print(f"Overall Accuracy: {overall_acc:.4f} ({overall_acc*100:.2f}%)")
    print("-" * 60)
  
    report = classification_report(all_labels, all_preds, target_names=class_names, digits=4)
    print(report)
    print("-" * 60)

if __name__ == "__main__":
    main()