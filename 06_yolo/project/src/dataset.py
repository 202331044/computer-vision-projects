import os
import shutil
from tqdm import tqdm
from utils import pascal_to_yolo

def create_yolo_dataset(
    files, 
    image_dir, 
    save_img_dir, 
    xml_dir, 
    label_dir, 
    class_to_idx,
    year
):

    """
    Convert PASCAL VOC annotations into YOLO format
    and organize images and labels into the dataset directory.

    Args:
        files (list): List of image filenames.
        image_dir (str): Directory containing original images.
        save_img_dir (str): Directory to save copied images.
        xml_dir (str): Directory containing PASCAL VOC XML annotations.
        label_dir (str): Directory to save YOLO TXT labels.
        class_to_idx (dict): Dictionary mapping class names to class IDs.
        year (int or str): Dataset year (e.g., 2007 or 2012).

    Returns:
        None
    """

    os.makedirs(save_img_dir, exist_ok=True)
    os.makedirs(label_dir, exist_ok=True)

    for filename in tqdm(files):
        basename = os.path.splitext(filename)[0]
        new_basename = f'{year}_{basename}'

        shutil.copy(
            os.path.join(image_dir, basename + ".jpg"),
            os.path.join(save_img_dir, new_basename+ ".jpg")
        )

        # Convert PASCAL VOC XML annotation to YOLO TXT format
        pascal_to_yolo(
            os.path.join(xml_dir, basename + ".xml"), 
            os.path.join(label_dir, new_basename + ".txt"),
            class_to_idx
        )