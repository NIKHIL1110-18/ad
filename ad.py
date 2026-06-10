import torch, torch.nn as nn, torch.optim as optim
from torchvision import transforms, models
from torchvision.models import efficientnet_b3, EfficientNet_B3_Weights
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from pathlib import Path
import os
import numpy as np

# NEW: Added precision_score and recall_score to the imports
from sklearn.metrics import (f1_score, confusion_matrix, classification_report, 
                             roc_curve, auc, precision_score, recall_score)
from sklearn.preprocessing import label_binarize

matplotlib_cache_dir = Path('.matplotlib_cache').resolve()
matplotlib_cache_dir.mkdir(exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', str(matplotlib_cache_dir))

import matplotlib.pyplot as plt
import seaborn as sns

# ================= DATASET =================
class MRIDataset(Dataset):
    def __init__(self, root, transform=None):
        self.paths, self.labels = [], []
        self.classes = ['Moderate_Dementia','Mild_Dementia','Very_mild_dementia','Non_Dementia']
        self.class_to_idx = {c:i for i,c in enumerate(self.classes)}
        image_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
        
        abs_root = Path(root).resolve()
        
        for c in self.classes:
            class_dir = abs_root / c
            for img in class_dir.glob('*'):
                if img.name.startswith('._') or img.name.startswith('.'):
                    continue
                if img.suffix.lower() not in image_exts:
                    continue
                
                self.paths.append(str(img))
                self.labels.append(self.class_to_idx[c])
                
        self.transform = transform

    def __len__(self): return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert('RGB')
        if self.transform: img = self.transform(img)
        return img, self.labels[i]

# ================= TRANSFORMS =================
train_tf = transforms.Compose([
    transforms.Resize(300),         
    transforms.CenterCrop(288),     
    transforms.RandomAffine(degrees=5, translate=(0.02, 0.02), scale=(0.98, 1.02)),
    transforms.RandomApply([
        transforms.ElasticTransform(alpha=25.0, sigma=5.0)
    ], p=0.3), 
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.1, contrast=0.1), 
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]) 
])

val_tf = transforms.Compose([
    transforms.Resize(300),
    transforms.CenterCrop(288),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

# ================= MODEL =================
class EfficientNetModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = efficientnet_b3(weights=EfficientNet_B3_Weights.DEFAULT)
        in_features = self.model.classifier[1].in_features
        self.model.classifier = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),   
            nn.ReLU(), 
            nn.Dropout(0.6),
            nn.Linear(512, 4)
        )
    def forward(self,x): return self.model(x)

# ================= MAIN EXECUTION BLOCK =================
if __name__ == '__main__':
    
    # ================= SETUP & HARDWARE =================
    if torch.cuda.is_available(): device = 'cuda'
    elif torch.backends.mps.is_available(): device = 'mps'
    else: device = 'cpu'
    print(f"Training on device: {device}")
    torch.set_num_threads(os.cpu_count() or 1)

    train_ds = MRIDataset('./Data/train', train_tf)
    val_ds   = MRIDataset('./Data/test', val_tf)

    if len(train_ds) == 0:
        print(f"CRITICAL ERROR: No images found in {Path('./Data/train').resolve()}")
        exit()

    class_counts = np.bincount(train_ds.labels)
    class_weights = 1.0 / torch.tensor(class_counts, dtype=torch.float)
    sample_weights = class_weights[train_ds.labels]
    sampler = torch.utils.data.WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)

    num_workers = 4 if device == 'cuda' else 0
    pin_memory = device == 'cuda'

    train_loader = DataLoader(train_ds, batch_size=16, sampler=sampler, num_workers=num_workers, pin_memory=pin_memory)
    val_loader   = DataLoader(val_ds, batch_size=16, num_workers=num_workers, pin_memory=pin_memory)

    model = EfficientNetModel().to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=45) 

    best_f1, patience, counter = 0, 15, 0 

    # ================= TRAINING LOOP =================
    for epoch in range(50):
        
        if epoch == 0:
            print("\n--- Phase 1: Freezing Backbone, Training Head Only ---")
            for param in model.model.features.parameters():
                param.requires_grad = False
            optimizer = optim.AdamW(model.model.classifier.parameters(), lr=1e-3, weight_decay=1e-3)

        elif epoch == 5:
            print("\n--- Phase 2: Unfreezing Backbone, Fine-tuning Entire Model ---")
            for param in model.model.features.parameters():
                param.requires_grad = True
            optimizer = optim.AdamW([
                {'params': model.model.features.parameters(), 'lr': 1e-5},
                {'params': model.model.classifier.parameters(), 'lr': 1e-4}
            ], weight_decay=1e-3) 
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=45)

        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        all_preds, all_targets = [], []
        all_probs = [] 
        
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                
                probs = torch.softmax(out, dim=1)
                pred = out.argmax(1)
                
                all_probs.extend(probs.cpu().numpy())
                all_preds.extend(pred.cpu().numpy())
                all_targets.extend(y.cpu().numpy())

        # --- NEW: Calculate all 4 metrics ---
        acc = (np.array(all_preds) == np.array(all_targets)).mean()
        macro_precision = precision_score(all_targets, all_preds, average='macro', zero_division=0)
        macro_recall = recall_score(all_targets, all_preds, average='macro', zero_division=0)
        macro_f1 = f1_score(all_targets, all_preds, average='macro', zero_division=0)
        
        if epoch >= 5: 
            scheduler.step()

        # --- NEW: Print all metrics per epoch ---
        print(f"Epoch {epoch+1:02d} | Acc: {acc*100:.2f}% | Precision: {macro_precision:.4f} | Recall: {macro_recall:.4f} | F1: {macro_f1:.4f}")

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            counter = 0
            torch.save(model.state_dict(), "best_model.pth")
        else:
            counter += 1
            if counter >= patience or epoch == 49:
                print(f"\nTraining Complete. Best Validation F1: {best_f1:.4f}")
                
                # --- CLASSIFICATION REPORT ---
                class_names = ['Moderate', 'Mild', 'Very Mild', 'Non']
                print("\nClassification Report (Final Epoch):")
                print(classification_report(all_targets, all_preds, target_names=class_names, zero_division=0))
                
                # --- CONFUSION MATRIX ---
                cm = confusion_matrix(all_targets, all_preds)
                plt.figure(figsize=(8, 6))
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
                plt.title('Alzheimer\'s MRI Confusion Matrix')
                plt.ylabel('Actual True Diagnosis')
                plt.xlabel('Model\'s Prediction')
                confusion_matrix_path = Path('confusion_matrix_result.png').resolve()
                plt.savefig(confusion_matrix_path, bbox_inches='tight')
                print(f"\nVisual Confusion Matrix saved as: {confusion_matrix_path}")
                plt.close() 
                
                # --- ROC CURVE ---
                y_bin = label_binarize(all_targets, classes=[0, 1, 2, 3])
                all_probs = np.array(all_probs)
                
                plt.figure(figsize=(10, 8))
                colors = ['red', 'blue', 'green', 'orange']
                
                for i, color in zip(range(4), colors):
                    fpr, tpr, _ = roc_curve(y_bin[:, i], all_probs[:, i])
                    roc_auc = auc(fpr, tpr)
                    plt.plot(fpr, tpr, color=color, lw=2,
                             label=f'ROC curve for {class_names[i]} (AUC = {roc_auc:.2f})')
                    
                plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Guessing')
                
                plt.xlim([0.0, 1.0])
                plt.ylim([0.0, 1.05])
                plt.xlabel('False Positive Rate')
                plt.ylabel('True Positive Rate')
                plt.title('Multi-class ROC Curve for Alzheimer\'s MRI')
                plt.legend(loc="lower right")
                
                roc_curve_path = Path('roc_curve_result.png').resolve()
                plt.savefig(roc_curve_path, bbox_inches='tight')
                print(f"Visual ROC Curve saved as: {roc_curve_path}")
                plt.close()
                
                break
