import cv2
import torch
import numpy as np
import os
from torch.utils.data import Dataset
from torchvision.datasets import VOCDetection
from config import Config as cf
from PIL import Image

class VOCDataset(Dataset):
    """
    PASCAL VOC dataset for YOLO v1 object detection.

    Each image is resized with its aspect ratio preserved and padded
    to the target dimensions. Bounding box annotations are converted
    into grid-based YOLO targets.
    """

    def __init__(
        self,
        year,
        image_set, 
        grid_size,
        class_to_idx,
        width, 
        height, 
        transform = None,
    ):  
        """
        Initialize the VOC dataset and load image annotations.

        Args:
            year (str): VOC dataset year (e.g., '2007').
            image_set (str): Dataset split ('train', 'val', or 'test').
            grid_size (int): Grid size (S).
            class_to_idx (dict): Mapping from class names to class indices.
            width (int): Target image width.
            height (int): Target image height.
            transform (callable, optional): Transformation applied to images.

        Attributes:
            images (list): Paths to the dataset images.
            labels (list): Bounding box annotations for each image.
            filenames (list): Image filenames.
        """

        self.year = year
        self.image_set = image_set
        self.S = grid_size
        self.C = len(class_to_idx)
        self.W = width
        self.H = height
        self.transform = transform
    
        extract_path = cf.EXTRACT_DIR
        if image_set == 'test':
            extract_path = extract_path / 'test'

        dataset = VOCDetection(
                root = extract_path,
                year = self.year,
                image_set = self.image_set,
                download = False,
            )
        
        self.images, self.labels, self.filenames = self.make_dataset(dataset, class_to_idx)
    
    def make_dataset(self, dataset, class_to_idx):
        """
        Extract image paths and convert VOC annotations into bounding boxes.

        Args:
            dataset (VOCDetection): PASCAL VOC dataset.
            class_to_idx (dict): Mapping from class names to class indices.

        Returns:
            tuple:
                list: Image paths.
                list: Bounding box annotations for each image. Each object is
                    represented as [x_center, y_center, width, height, class_idx]
                    in pixel coordinates.
                list: Image filenames.
        """

        images = []
        labels = []
        filenames = []

        for idx, (_, annotations) in enumerate(dataset):
            label = []
            objects = annotations['annotation'].get('object', [])

            if isinstance(objects, dict):
                objects = [objects]

            for obj in objects:
                bbox = obj['bndbox']
                
                xmin = float(bbox['xmin'])
                ymin = float(bbox['ymin'])
                xmax = float(bbox['xmax'])
                ymax = float(bbox['ymax'])

                width = xmax - xmin
                height = ymax - ymin
                x_center = xmin + (width / 2)
                y_center = ymin + (height / 2)
                class_idx = class_to_idx[obj['name']]

                label.append([x_center, y_center, width, height, class_idx])

            labels.append(label)
            images.append(dataset.images[idx])
            filenames.append(os.path.basename(dataset.images[idx]))

        return images, labels, filenames

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        """
        Load an image and convert its annotations into YOLO v1 targets.

        The image is resized while preserving its aspect ratio, then padded
        to the target dimensions. Bounding box coordinates are adjusted
        accordingly and assigned to grid cells.

        Args:
            idx (int): Index of the image.

        Returns:
            tuple:
                Tensor or ndarray: Resized and padded image, depending on transform.
                Tensor: YOLO target with shape [S, S, 5 + C]. Each grid cell
                    contains [x, y, w, h, objectness, class_probs].
                str: Image filename.

        Notes:
            - x and y are center offsets relative to the assigned grid cell.
            - w and h are normalized by the target image dimensions.
            - Only one object is assigned to each grid cell.
        """

        with Image.open(self.images[idx]) as img:
            image = np.array(img.convert('RGB'))

        label = self.labels[idx]
        filename = self.filenames[idx]

        # Resize the image while preserving its aspect ratio.
        img_h, img_w = image.shape[:2]
        scale = min(
            self.W / img_w, 
            self.H / img_h
        )

        resized_w = int(img_w * scale)
        resized_h = int(img_h * scale)
        
        resized_img = cv2.resize(image, (resized_w, resized_h))

        # Pad the resized image to the target dimensions.
        pad_w = self.W - resized_w
        pad_h = self.H - resized_h

        left, top = pad_w // 2, pad_h // 2
        right, bottom = pad_w - left, pad_h - top

        padded_img = cv2.copyMakeBorder(
            resized_img,
            top,
            bottom,
            left,
            right,
            cv2.BORDER_CONSTANT,
            value = (114, 114, 114),
        )

        # Apply image transformations, if specified.
        if self.transform is not None:
            padded_img = self.transform(padded_img)

        # Initialize the YOLO target tensor.
        target_bbox = torch.zeros(
            self.S,
            self.S,
            5 + self.C, 
            dtype = torch.float32
        )

        x_scale = resized_w / img_w
        y_scale = resized_h / img_h

        for x, y, w, h, class_idx in label:
            # Scale and normalize bounding box coordinates.
            x = (x * x_scale + left) / self.W
            y = (y * y_scale + top) / self.H

            w = (w * x_scale) / self.W
            h = (h * y_scale) / self.H

            # Assign each bounding box to its corresponding grid cell.
            grid_x = x * self.S
            grid_y = y * self.S

            col = min(int(grid_x), self.S - 1)
            row = min(int(grid_y), self.S - 1)
            
            # Keep only the first object assigned to each grid cell.
            if target_bbox[row, col, 4] == 1:
                continue

            one_hot_classes = torch.zeros(self.C)
            one_hot_classes[class_idx] = 1.0

            target_bbox[row, col] = torch.cat([
                torch.tensor([
                    grid_x - col, 
                    grid_y - row, 
                    w, 
                    h,
                    1
                ]),
                one_hot_classes
            ])
        
        return padded_img, target_bbox, filename