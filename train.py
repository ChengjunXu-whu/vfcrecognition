import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import transforms, datasets
import os
import argparse
from tqdm import tqdm
import copy

try:
    from ms_darnet import MSDARNet
except ImportError:
    print("Error: ms_darnet.py not found.")
    exit(1)

def get_args():

    parser = argparse.ArgumentParser(description="Train MSDARNet")
    
    # --- 参数 ---
    parser.add_argument('--epochs', type=int, default=200, help='训练的总轮数')
    parser.add_argument('--batch_size', type=int, default=32, help='批大小')
    parser.add_argument('--lr', type=float, default=2e-4, help='初始学习率')
    parser.add_argument('--data_dir', type=str, default=r"E:/My_model1/datasets1", help='数据集根目录')
    parser.add_argument('--save_path', type=str, default="best_ms_darnet.pth", help='模型保存路径')
    parser.add_argument('--num_workers', type=int, default=4, help='数据加载线程数 (Windows建议设为0或2)')
    
    # 解析参数
    args = parser.parse_args()
    return args

def main():
    # 1. 获取参数
    args = get_args()
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("-" * 30)
    print(f"Running on: {DEVICE}")
    print(f"Epochs: {args.epochs} | Batch: {args.batch_size} | LR: {args.lr}")
    print(f"Data: {args.data_dir}")
    print("-" * 30)

    # 2. 自动检测类别数
    if os.path.exists(args.data_dir):
        temp_ds = datasets.ImageFolder(root=args.data_dir)
        NUM_CLASSES = len(temp_ds.classes)
        print(f"Detected {NUM_CLASSES} classes: {temp_ds.classes}")
    else:
        print(f"Error: Dataset path '{args.data_dir}' not found.")
        exit(1)

    # 3. 数据预处理
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    # 4. 加载数据集
    dataset = datasets.ImageFolder(root=args.data_dir, transform=transform)
    
    # 划分训练集和验证集
    val_size = int(len(dataset) * 0.2)
    train_size = len(dataset) - val_size
    train_set, val_set = random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    
    print(f"Train samples: {len(train_set)} | Val samples: {len(val_set)}")

    # 5. 模型初始化
    model = MSDARNet(num_classes=NUM_CLASSES).to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    
    best_acc = 0.0
    
    # 6. 开始训练循环
    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
    
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        
        for x, y in pbar:
            x, y = x.to(DEVICE), y.to(DEVICE)
            
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})
            
        epoch_loss = running_loss / len(train_loader)
            

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                outputs = model(x)
                _, predicted = torch.max(outputs.data, 1)
                total += y.size(0)
                correct += (predicted == y).sum().item()
        
        acc = correct / total
        print(f"Epoch {epoch+1} Result: Loss={epoch_loss:.4f}, Val Acc={acc:.4f}")
        
        # 保存最佳模型
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), args.save_path)
            print(f" -> New Best Accuracy! Model saved to {args.save_path}")
            
    print(f"Training Done. Best Validation Accuracy: {best_acc:.4f}")

if __name__ == "__main__":
    main()