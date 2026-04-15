import numpy as np, torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms

class NPZDataset(Dataset):
    def __init__(self, path):
        d = np.load(path)
        self.x = d["images"]/255.0
        self.yg = d["labels"]
        self.classes = sorted(set(self.yg))
        self.map = {c:i for i,c in enumerate(self.classes)}
        self.yl = [self.map[y] for y in self.yg]
        
        self.is_train = "train" in path.lower()
        if self.is_train:
            self.transform = transforms.Compose([
                transforms.Resize((32, 32)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((32, 32)),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])

    def __len__(self): return len(self.yl)

    def __getitem__(self,i):
        x = torch.tensor(self.x[i]).permute(2,0,1).float()
        x = self.transform(x)
        return x, self.yl[i], self.yg[i]

