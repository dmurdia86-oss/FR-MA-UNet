# %% Cell 1
!pip install --upgrade pip
!pip install -q segmentation-models-pytorch


# %% Cell 2
import os, math, cv2, tqdm, torch, numpy as np, matplotlib.pyplot as plt, seaborn as sns
from pathlib import Path
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.nn.functional as F
import albumentations as A
from albumentations.pytorch import ToTensorV2
from scipy.ndimage import generic_filter

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")


# %% Cell 3
import segmentation_models_pytorch as smp
print("✅ SMP installed:", smp.__version__)


# %% Cell 4
ROOT = Path("/kaggle/input/bcss-dataset/BCSS")
RGB_DIR = ROOT / "rgbs_colorNormalized"
MASK_DIR = ROOT / "masks"

SELECTED = {1: 0, 2: 1, 3: 2, 4: 3}  # tumor, stroma, lymph, necrosis
BACKGROUND_LABEL = 0
NUM_CLASSES = len(SELECTED) + 1
CLASS_NAMES = ['background', 'tumor', 'stroma', 'lymph', 'necrosis']


# %% Cell 5
#[3] Fuzzy-Rough feature extraction
def fuzzy_membership_channel(channel):
    ch = channel.astype(np.float32)
    lo, hi = ch.min(), ch.max()
    if hi - lo < 1e-6:
        return np.zeros_like(ch)
    x = (ch - lo) / (hi - lo)
    return 3 * x**2 - 2 * x**3

def edge_membership(gray):
    gx = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx**2 + gy**2)
    if mag.max() > 0:
        mag /= mag.max()
    return 3 * mag**2 - 2 * mag**3

def local_entropy(gray, size=9):
    bins = 16; eps = 1e-8
    def ent_func(values):
        h, _ = np.histogram(values, bins=bins, range=(0,255), density=True)
        h += eps
        return -np.sum(h * np.log2(h))
    ent = generic_filter(gray.astype(np.uint8), ent_func, size=size)
    return ent / math.log2(bins)

def rough_boundary_from_mask(mask_patch):
    fg = (mask_patch > 0).astype(np.uint8)
    kernel = np.ones((3,3), np.uint8)
    dil = cv2.dilate(fg, kernel, iterations=1)
    er = cv2.erode(fg, kernel, iterations=1)
    return (dil - er).astype(np.float32)

def compute_fuzzy_features(rgb, mask):
    r, g, b = rgb[...,0], rgb[...,1], rgb[...,2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    f_r, f_g, f_b = fuzzy_membership_channel(r), fuzzy_membership_channel(g), fuzzy_membership_channel(b)
    e = edge_membership(gray)
    ent = local_entropy(gray, size=9)
    boundary = rough_boundary_from_mask(mask)
    return np.stack([f_r, f_g, f_b, e, ent, boundary], axis=-1).astype(np.float32)


# %% Cell 6
# [4] Visualization helper for fuzzy features
def visualize_fuzzy_features(img_path, mask_path):
    img = np.array(Image.open(img_path))
    mask = np.array(Image.open(mask_path))
    feats = compute_fuzzy_features(img, mask)
    titles = ['Fuzzy R','Fuzzy G','Fuzzy B','Edge','Entropy','Rough Boundary']

    plt.figure(figsize=(12,6))
    plt.subplot(2,4,1); plt.imshow(img); plt.title('RGB'); plt.axis('off')
    for i in range(6):
        plt.subplot(2,4,i+2)
        plt.imshow(feats[...,i], cmap='gray')
        plt.title(titles[i]); plt.axis('off')
    plt.tight_layout(); plt.show()


# %% Cell 7
# [5] Train/Validation Split + Cached Dataset + DataLoader
from collections import Counter
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2
import pickle

def dominant_class(mask_path):
    mask = np.array(Image.open(mask_path))
    vals, counts = np.unique(mask, return_counts=True)
    return int(vals[np.argmax(counts)]) if len(vals) else 0

IMG_EXTS = ['*.png', '*.tif', '*.jpg']
all_images = []
for ext in IMG_EXTS:
    all_images.extend(sorted(list(RGB_DIR.glob(ext))))
all_masks = [MASK_DIR / p.name for p in all_images]

if len(all_images) == 0:
    raise FileNotFoundError(f"No images found in {RGB_DIR}!")
if len(all_images) != len(all_masks):
    raise ValueError("Number of images and masks do not match!")

labels = [dominant_class(m) for m in tqdm(all_masks, desc="Analyzing masks")]

class_counts = Counter(labels)
labels_for_split = [l if class_counts[l] > 1 else 0 for l in labels]

train_imgs, val_imgs = train_test_split(
    all_images,
    test_size=0.2,
    random_state=42,
    stratify=labels_for_split
)
print(f"Train images: {len(train_imgs)}, Validation images: {len(val_imgs)}")
print("Class distribution:", Counter(labels))


train_tf = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.RandomBrightnessContrast(p=0.5),
    ToTensorV2()
])
val_tf = A.Compose([ToTensorV2()])


# %% Cell 8
class BCSSDatasetFast(Dataset):
    """
    BCSS dataset with precomputed fuzzy features.
    Features are cached to disk to avoid recomputation.
    Includes safety checks and skips unreadable items.
    """
    def __init__(self, image_paths, mask_dir, transform=None, resize=(512,512),
                 cache_file='fuzzy_cache.pkl', verbose=True):
        self.image_paths = image_paths
        self.mask_dir = mask_dir
        self.transform = transform
        self.resize = resize
        self.verbose = verbose
        self.cache_file = cache_file

        if Path(cache_file).exists():
            if self.verbose: print(f"✅ Loading cached fuzzy features from {cache_file}...")
            with open(cache_file, 'rb') as f:
                data = pickle.load(f)
                self.features = data['features']
                self.masks = data['masks']
        else:
            if self.verbose: print(f"⚙️ Precomputing fuzzy features (resize={resize})...")
            self.features, self.masks = [], []

            for img_path in tqdm(self.image_paths):
                mask_path = self.mask_dir / img_path.name
                try:
                    img = np.array(Image.open(img_path).convert('RGB'))
                    mask = np.array(Image.open(mask_path))

                    if self.resize:
                        img = np.array(Image.fromarray(img).resize(self.resize, resample=Image.BILINEAR))
                        mask = np.array(Image.fromarray(mask).resize(self.resize, resample=Image.NEAREST))

                    # Map classes
                    out_mask = np.full_like(mask, 0)
                    for orig, new in SELECTED.items():
                        out_mask[mask == orig] = new + 1

                    # Compute fuzzy features
                    r,g,b = img[...,0], img[...,1], img[...,2]
                    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
                    f_r = fuzzy_membership_channel(r)
                    f_g = fuzzy_membership_channel(g)
                    f_b = fuzzy_membership_channel(b)
                    e   = edge_membership(gray)
                    ent = local_entropy(gray, size=9)
                    boundary = rough_boundary_from_mask(out_mask)
                    feats = np.stack([f_r,f_g,f_b,e,ent,boundary], axis=-1).astype(np.float32)

                    self.features.append(feats)
                    self.masks.append(out_mask)
                except Exception as ex:
                    print(f"⚠️ Skipping {img_path.name}: {ex}")

            with open(cache_file, 'wb') as f:
                pickle.dump({'features': self.features, 'masks': self.masks}, f)
            if self.verbose: print(f"💾 Saved fuzzy features to {cache_file}")

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        try:
            x = self.features[idx]
            y = self.masks[idx]
            combined = np.concatenate([x[:,:,:3], x[:,:,3:]], axis=-1)

            if self.transform:
                augmented = self.transform(image=combined, mask=y)
                x = augmented['image']
                y = augmented['mask'].long()
            else:
                x = torch.from_numpy(np.transpose(combined, (2,0,1))).float()
                y = torch.from_numpy(y).long()

            return x, y
        except Exception as ex:
            print(f"⚠️ Error loading item {idx}: {ex}")
            return None


# %% Cell 9
train_ds = BCSSDatasetFast(
    train_imgs,
    MASK_DIR,
    transform=train_tf,
    resize=(512,512),
    cache_file='train_fuzzy_cache.pkl'
)

val_ds = BCSSDatasetFast(
    val_imgs,
    MASK_DIR,
    transform=val_tf,
    resize=(512,512),
    cache_file='val_fuzzy_cache.pkl'
)

train_loader = DataLoader(train_ds, batch_size=2, shuffle=True)
val_loader   = DataLoader(val_ds, batch_size=2, shuffle=False)


# %% Cell 10
import os

print("Current working directory:", os.getcwd())
print("Files in directory:", os.listdir('.'))


# %% Cell 11
model = smp.Unet(encoder_name='resnet34', encoder_weights='imagenet', in_channels=6, classes=NUM_CLASSES).to(DEVICE)


# %% Cell 12
from tqdm import tqdm
class DiceLoss(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, logits, target):
        """
        logits: [B, C, H, W]
        target: [B, H, W] with class indices
        """
        probs = F.softmax(logits, dim=1)
        target_onehot = F.one_hot(target, num_classes=logits.shape[1]) \
                            .permute(0,3,1,2).float()
        
        num = 2 * (probs * target_onehot).sum(dim=(2,3))  # [B, C]
        den = (probs + target_onehot).sum(dim=(2,3))      # [B, C]
        dice_per_class = 1 - (num + self.eps) / (den + self.eps)
        
        return dice_per_class.mean()  # scalar: averaged over batch and classes

class ComboLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.ce = nn.CrossEntropyLoss()
        self.dice = DiceLoss()

    def forward(self, logits, target):
        return self.ce(logits, target) + self.dice(logits, target)

def train_model(model, train_loader, val_loader, epochs=20, lr=1e-4):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = ComboLoss()

    for e in range(epochs):
        model.train()
        tr_loss = 0
        for x, y in tqdm(train_loader, desc=f"Epoch {e+1}"):
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            out = model(x)
            loss = loss_fn(out, y)
            loss.backward()
            opt.step()
            tr_loss += loss.item()
        print(f"Epoch {e+1}: Train Loss = {tr_loss/len(train_loader):.4f}")

    torch.save(model.state_dict(), 'bcss_fuzzyrough_resnet34.pth')
    print("✅ Model saved as bcss_fuzzyrough_resnet34.pth")
    return model


# %% Cell 13
def evaluate_model(model, dataloader, num_classes=NUM_CLASSES, class_names=CLASS_NAMES):
    model.eval()
    all_preds, all_trues = [], []

    with torch.no_grad():
        for x, y in tqdm(dataloader, desc="Evaluating"):
            x = x.to(DEVICE)
            preds = model(x).argmax(dim=1).cpu().numpy()
            y = y.numpy()
            for p, t in zip(preds, y):
                all_preds.append(p.flatten())
                all_trues.append(t.flatten())

    all_preds = np.concatenate(all_preds)
    all_trues = np.concatenate(all_trues)

    # Confusion matrix
    cm = confusion_matrix(all_trues, all_preds, labels=list(range(num_classes)))
    cm_norm = cm.astype(np.float32) / (cm.sum(axis=1, keepdims=True) + 1e-6)

    plt.figure(figsize=(6,5))
    sns.heatmap(cm_norm, annot=True, cmap='Blues', xticklabels=class_names, yticklabels=class_names, fmt=".2f")
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Normalized Confusion Matrix')
    plt.show()

    # Per-class metrics
    dice_list, iou_list, acc_list = [], [], []
    for c in range(num_classes):
        tp = np.logical_and(all_preds==c, all_trues==c).sum()
        fp = np.logical_and(all_preds==c, all_trues!=c).sum()
        fn = np.logical_and(all_preds!=c, all_trues==c).sum()

        if tp + fp + fn == 0:  # Class missing in validation
            dice, iou, pa = 0.0, 0.0, 0.0
        else:
            dice = (2*tp)/(2*tp + fp + fn + 1e-6)
            iou  = tp/(tp + fp + fn + 1e-6)
            pa   = tp/(tp + fn + 1e-6)

        dice_list.append(dice)
        iou_list.append(iou)
        acc_list.append(pa)

    print("\nPer-class metrics:")
    for name, d, i, a in zip(class_names, dice_list, iou_list, acc_list):
        print(f" {name:12s} Dice={d:.3f}  IoU={i:.3f}  PixelAcc={a:.3f}")

    print(f"\nMean Dice={np.mean(dice_list):.3f} | Mean IoU={np.mean(iou_list):.3f} | Mean PixelAcc={np.mean(acc_list):.3f}")
    overall_acc = (all_preds == all_trues).sum() / len(all_trues)
    print(f"Overall Pixel Accuracy={overall_acc:.3f}")


# %% Cell 14
def visualize_prediction(model, img_path, mask_path, num_classes=NUM_CLASSES, class_names=CLASS_NAMES):
    model.eval()
    
  
    img = np.array(Image.open(img_path))
    mask = np.array(Image.open(mask_path))
    mask = np.clip(mask, 0, num_classes-1)  # ensure mask values are valid
    
    
    feats = compute_fuzzy_features(img, mask)
    img_norm = img.astype(np.float32)/255.0
    combined = np.concatenate([img_norm, feats], axis=-1)
    
    
    x = torch.from_numpy(np.transpose(combined, (2,0,1))).unsqueeze(0).float().to(DEVICE)

    
    with torch.no_grad():
        pred = model(x).argmax(dim=1).squeeze().cpu().numpy()
    
    
    pred = np.clip(pred, 0, num_classes-1)
    
    
    fig, ax = plt.subplots(1, 3, figsize=(12,4))
    ax[0].imshow(img); ax[0].set_title('RGB')
    ax[1].imshow(mask, cmap='tab20', vmin=0, vmax=num_classes-1); ax[1].set_title('Ground Truth')
    ax[2].imshow(pred, cmap='tab20', vmin=0, vmax=num_classes-1); ax[2].set_title('Prediction')
    for a in ax: a.axis('off')
    plt.tight_layout()
    plt.show()


# %% Cell 15
#Example
model = train_model(model, train_loader, val_loader, epochs=10, lr=1e-4)
evaluate_model(model, val_loader)
visualize_prediction(model, val_imgs[0], MASK_DIR/val_imgs[0].name)


# %% Cell 16
# Visualize prediction on first validation image
visualize_prediction(model, val_imgs[0], MASK_DIR / val_imgs[0].name)

