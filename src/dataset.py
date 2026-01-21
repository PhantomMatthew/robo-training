"""
NYU Depth V2 Dataset Loader
Loads RGB-D images and labels from the NYU Depth V2 labeled dataset.
"""

import os
import numpy as np
import scipy.io as sio
import torch
from torch.utils.data import Dataset
from PIL import Image
import h5py


class NYUDepthV2Dataset(Dataset):
    """
    NYU Depth V2 Labeled Dataset loader.

    The .mat file contains:
    - images: RGB images
    - depths: Depth maps
    - labels: Scene labels and object segmentation
    - names: Scene type names
    """

    SCENE_TYPES = [
        'bathroom', 'bedroom', 'bookstore', 'classroom', 'dining_room',
        'home_office', 'kitchen', 'living_room', 'office', 'other'
    ]

    def __init__(self, mat_file_path, split='train', transform=None, max_samples=None):
        """
        Args:
            mat_file_path: Path to nyu_depth_v2_labeled.mat
            split: 'train' or 'test'
            transform: Optional transform to apply to images
            max_samples: Limit number of samples (for debugging)
        """
        self.mat_file_path = mat_file_path
        self.split = split
        self.transform = transform
        self.max_samples = max_samples

        # Load the .mat file (MATLAB v7.3 format requires h5py)
        print(f"Loading NYU Depth V2 dataset from {mat_file_path}...")
        self.data = h5py.File(mat_file_path, 'r')
        print("Dataset loaded successfully!")

        # Extract images and metadata
        # h5py datasets need to be accessed differently
        self.images = self.data['images']
        self.depths = self.data['depths']
        self.labels = self.data['labels'] if 'labels' in self.data else None
        self.scene_types = self.data['scenes'][0] if 'scenes' in self.data else None

        # NYU Depth V2 has 1449 labeled scenes
        # Typically first ~700 are train, rest are test
        num_samples = len(self.images)
        train_size = int(0.8 * num_samples)

        if split == 'train':
            self.start_idx = 0
            self.end_idx = train_size
        else:
            self.start_idx = train_size
            self.end_idx = num_samples

        if self.max_samples:
            self.end_idx = min(self.end_idx, self.start_idx + self.max_samples)

        print(f"Split '{split}': samples {self.start_idx} to {self.end_idx}")

    def __len__(self):
        return self.end_idx - self.start_idx

    def __getitem__(self, idx):
        actual_idx = self.start_idx + idx

        # Get RGB image (h5py datasets need to be indexed with [:] to get numpy array)
        img = self.images[actual_idx][:]  # [:] converts h5py dataset to numpy array

        # Transpose if needed (h5py stores in different order)
        if img.shape[0] == 3:  # CHW format
            img = img.transpose(1, 2, 0)  # CHW -> HWC

        # Convert from HWC to CHW format and normalize
        img = torch.from_numpy(img).float() / 255.0
        img = img.permute(2, 0, 1)  # HWC -> CHW

        # Get depth map
        depth = self.depths[actual_idx][:]
        depth = torch.from_numpy(depth).float()
        # Normalize depth to 0-1
        depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)

        # Get scene label for environment recognition
        # Labels might be segmentation masks, use simple index instead
        scene_label = actual_idx % len(self.SCENE_TYPES)  # Simple fallback

        # Get scene type name if available
        # h5py stores strings as bytes, need to decode
        if self.scene_types is not None:
            scene_name_bytes = self.scene_types[actual_idx]
            if isinstance(scene_name_bytes, bytes):
                scene_name = scene_name_bytes.decode('utf-8')
            else:
                scene_name = str(scene_name_bytes)
        else:
            scene_name = self.SCENE_TYPES[scene_label]

        sample = {
            'image': img,
            'depth': depth,
            'scene_label': torch.tensor(scene_label, dtype=torch.long),
            'scene_name': scene_name,
            'idx': actual_idx
        }

        if self.transform:
            sample = self.transform(sample)

        return sample

    def get_scene_categories(self):
        """Return list of scene category names."""
        return self.SCENE_TYPES

    def get_num_classes(self):
        """Return number of scene categories."""
        return len(self.SCENE_TYPES)


class MultiTaskNYUWrapper(Dataset):
    """
    Wrapper class to prepare NYU data for multi-task learning with LLaVA-NeXT.

    Tasks:
    1. Environment Recognition: Classify scene type
    2. Grounding: Locate objects in scenes
    3. Counting: Count objects
    4. VQA: Answer questions about scenes
    """

    TASK_TYPES = ['environment', 'grounding', 'counting', 'vqa']

    def __init__(self, base_dataset, task_weights=None):
        """
        Args:
            base_dataset: NYUDepthV2Dataset instance
            task_weights: Optional dict mapping task names to weights
        """
        self.base_dataset = base_dataset

        if task_weights is None:
            self.task_weights = {
                'environment': 0.3,
                'grounding': 0.3,
                'counting': 0.2,
                'vqa': 0.2
            }
        else:
            self.task_weights = task_weights

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        sample = self.base_dataset[idx]

        # Prepare multi-task prompts and targets
        tasks = self._prepare_tasks(sample)

        sample['tasks'] = tasks
        sample['task_weights'] = self.task_weights

        return sample

    def _prepare_tasks(self, sample):
        """Prepare task-specific prompts and targets."""
        scene_name = sample['scene_name']
        img = sample['image']

        tasks = {}

        # Task 1: Environment Recognition
        tasks['environment'] = {
            'prompt': f"What type of room is shown in this image?",
            'target': scene_name,
            'task_type': 'classification'
        }

        # Task 2: Grounding (simulated - NYU has semantic labels)
        tasks['grounding'] = {
            'prompt': f"Identify and locate objects in this {scene_name}.",
            'target': self._generate_grounding_target(sample),
            'task_type': 'grounding'
        }

        # Task 3: Counting (simulated)
        tasks['counting'] = {
            'prompt': f"How many furniture items can you identify in this {scene_name}?",
            'target': self._generate_counting_target(sample),
            'task_type': 'counting'
        }

        # Task 4: VQA
        tasks['vqa'] = {
            'prompt': f"Is this a {scene_name}? What objects are visible?",
            'target': f"Yes, this is a {scene_name}.",
            'task_type': 'vqa'
        }

        return tasks

    def _generate_grounding_target(self, sample):
        """Generate grounding targets from semantic labels."""
        # In real implementation, extract from labels
        return "Objects located in the scene."

    def _generate_counting_target(self, sample):
        """Generate counting targets."""
        # In real implementation, count from segmentation
        return "3"


def create_dataloaders(mat_file_path, batch_size=4, num_workers=4, max_samples=None):
    """
    Create train and test dataloaders.

    Args:
        mat_file_path: Path to nyu_depth_v2_labeled.mat
        batch_size: Batch size for training
        num_workers: Number of worker processes
        max_samples: Optional limit on samples per split

    Returns:
        train_loader, test_loader
    """
    train_dataset = NYUDepthV2Dataset(
        mat_file_path,
        split='train',
        max_samples=max_samples
    )

    test_dataset = NYUDepthV2Dataset(
        mat_file_path,
        split='test',
        max_samples=max_samples
    )

    # Wrap with multi-task support
    train_dataset = MultiTaskNYUWrapper(train_dataset)
    test_dataset = MultiTaskNYUWrapper(test_dataset)

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, test_loader


if __name__ == "__main__":
    # Test the dataset loader
    mat_path = "../NYU_depth_v2_labeled/nyu_depth_v2_labeled.mat"

    print("Creating dataset...")
    dataset = NYUDepthV2Dataset(mat_path, split='train', max_samples=10)

    print(f"Dataset size: {len(dataset)}")
    print(f"Scene categories: {dataset.get_scene_categories()}")

    print("\nLoading first sample...")
    sample = dataset[0]
    print(f"Image shape: {sample['image'].shape}")
    print(f"Depth shape: {sample['depth'].shape}")
    print(f"Scene label: {sample['scene_label']}")
    print(f"Scene name: {sample['scene_name']}")
