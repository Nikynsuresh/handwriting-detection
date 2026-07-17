import os
import time
import json
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import sys
from unittest.mock import MagicMock
sys.modules['lzma'] = MagicMock()
import torchvision
import torchvision.transforms as transforms
EMNIST_CLASSES = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', 'a', 'b', 'd', 'e', 'g', 'h', 'n', 'q', 'r', 't', 'y']
LOG_FILE = 'training_log.json'

class EMNISTCNN(nn.Module):

    def __init__(self, num_classes=47):
        super(EMNISTCNN, self).__init__()
        self.features = nn.Sequential(nn.Conv2d(1, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.Conv2d(32, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(kernel_size=2, stride=2), nn.Dropout2d(0.25), nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(kernel_size=2, stride=2), nn.Dropout2d(0.25), nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(kernel_size=2, stride=2), nn.Dropout2d(0.25))
        self.classifier = nn.Sequential(nn.Linear(128 * 3 * 3, 512), nn.BatchNorm1d(512), nn.ReLU(inplace=True), nn.Dropout(0.5), nn.Linear(512, num_classes))

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

def update_log(status, current_epoch=0, total_epochs=0, progress=0.0, history=None, message=''):
    if history is None:
        history = []
        if os.path.exists(LOG_FILE):
            try:
                with open(LOG_FILE, 'r') as f:
                    history = json.load(f).get('history', [])
            except Exception:
                pass
    log_data = {'status': status, 'current_epoch': current_epoch, 'epochs': total_epochs, 'progress': round(progress, 2), 'history': history, 'message': message, 'timestamp': time.time()}
    with open(LOG_FILE, 'w') as f:
        json.dump(log_data, f, indent=4)

def train_model(epochs=10, batch_size=128, lr=0.001, dry_run=False):
    update_log('training', 0, epochs, 0.0, [], 'Downloading EMNIST dataset...')
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1736,), (0.3317,))])
    try:
        train_dataset = torchvision.datasets.EMNIST(root='./data', split='balanced', train=True, download=True, transform=transform)
        test_dataset = torchvision.datasets.EMNIST(root='./data', split='balanced', train=False, download=True, transform=transform)
    except Exception as e:
        update_log('failed', 0, epochs, 0.0, [], f'Failed to download/load dataset: {str(e)}')
        print(f'Error loading dataset: {e}')
        return
    if dry_run:
        train_dataset = torch.utils.data.Subset(train_dataset, range(100))
        test_dataset = torch.utils.data.Subset(test_dataset, range(50))
        epochs = 1
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    model = EMNISTCNN(num_classes=len(EMNIST_CLASSES)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)
    best_acc = 0.0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        epoch_start_time = time.time()
        for (batch_idx, (images, labels)) in enumerate(train_loader):
            (images, labels) = (images.to(device), labels.to(device))
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)
            (_, predicted) = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            if batch_idx % 200 == 0:
                print(f'Epoch {epoch}/{epochs} | Batch {batch_idx}/{len(train_loader)} | Loss: {loss.item():.4f}')
        train_loss = running_loss / total
        train_acc = 100.0 * correct / total
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for (images, labels) in test_loader:
                (images, labels) = (images.to(device), labels.to(device))
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)
                (_, predicted) = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
        val_loss = val_loss / val_total
        val_acc = 100.0 * val_correct / val_total
        epoch_time = time.time() - epoch_start_time
        scheduler.step(val_acc)
        print(f'Epoch {epoch}/{epochs} Summary - Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}% | Time: {epoch_time:.1f}s')
        history.append({'epoch': epoch, 'train_loss': round(train_loss, 4), 'train_acc': round(train_acc, 2), 'val_loss': round(val_loss, 4), 'val_acc': round(val_acc, 2), 'time': round(epoch_time, 1)})
        is_best = val_acc > best_acc
        if is_best:
            best_acc = val_acc
            torch.save(model.state_dict(), 'model.pth')
            print(f'New best model saved with Val Acc: {best_acc:.2f}%')
        progress = epoch / epochs * 100
        msg = f'Epoch {epoch}/{epochs} completed. Best Val Acc: {best_acc:.2f}%'
        update_log('training', epoch, epochs, progress, history, msg)
        if dry_run:
            break
    if dry_run:
        update_log('completed', epochs, epochs, 100.0, history, 'Dry run completed successfully.')
    else:
        update_log('completed', epochs, epochs, 100.0, history, f'Training completed successfully! Best validation accuracy: {best_acc:.2f}%')
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train EMNIST CNN Model')
    parser.add_argument('--epochs', type=int, default=10, help='number of epochs')
    parser.add_argument('--batch-size', type=int, default=128, help='batch size')
    parser.add_argument('--lr', type=float, default=0.001, help='learning rate')
    parser.add_argument('--dry-run', action='store_true', help='run a quick validation test')
    args = parser.parse_args()
    update_log('idle', 0, args.epochs, 0.0, [], 'Model training has not started.')
    train_model(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, dry_run=args.dry_run)