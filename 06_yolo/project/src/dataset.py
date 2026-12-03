import os
import shutil
from tqdm import tqdm
from utils import pascal_to_yolo, extract_voc_dataset, get_xml_files, make_data_yaml
from sklearn.model_selection import train_test_split

def create_dataset(config):
    """
    Extract VOC datasets, split training and validation data,
    convert annotations to YOLO format, and generate data.yaml.
    """
    
    tar_filenames = ['VOCtrainval_06-Nov-2007.tar', 'VOCtrainval_11-May-2012.tar']

    for tar_filename in tar_filenames:
        src = config.BASE_DIR / "data" / tar_filename
        local_tar = f'/content/{tar_filename}'
        extract_path = '/content/dataset'

        extract_voc_dataset(src, local_tar, extract_path)

    tar_filename = 'VOCtest_06-Nov-2007.tar'
    src = config.BASE_DIR / "data" / tar_filename
    local_tar = f'/content/{tar_filename}'
    extract_path = '/content/dataset/test'
        
    extract_voc_dataset(src, local_tar, extract_path)

    files_2007 = get_xml_files(config.XML_2007_DIR)
    files_2012 = get_xml_files(config.XML_2012_DIR)
    test_2007 = get_xml_files(config.XML_2007_TEST_DIR)

    train_2007, val_2007 = train_test_split(
        files_2007,
        test_size=0.2,
        random_state=42,
        shuffle=True
    )

    train_2012, val_2012 = train_test_split(
        files_2012,
        test_size=0.2,
        random_state=42,
        shuffle=True
    )

    create_yolo_dataset(
        train_2007, 
        config.IMG_2007_DIR,
        config.TRAIN_IMG_DIR, 
        config.XML_2007_DIR, 
        config.TRAIN_LABEL_DIR, 
        config.CLASS_TO_IDX,
        '2007'
    )

    create_yolo_dataset(
        val_2007, 
        config.IMG_2007_DIR,
        config.VAL_IMG_DIR, 
        config.XML_2007_DIR, 
        config.VAL_LABEL_DIR, 
        config.CLASS_TO_IDX,
        '2007'
    )

    create_yolo_dataset(
        train_2012, 
        config.IMG_2012_DIR,
        config.TRAIN_IMG_DIR, 
        config.XML_2012_DIR, 
        config.TRAIN_LABEL_DIR, 
        config.CLASS_TO_IDX,
        '2012'
    )

    create_yolo_dataset(
        val_2012, 
        config.IMG_2012_DIR,
        config.VAL_IMG_DIR, 
        config.XML_2012_DIR, 
        config.VAL_LABEL_DIR, 
        config.CLASS_TO_IDX,
        '2012'
    )

    create_yolo_dataset(
        test_2007, 
        config.IMG_2007_TEST_DIR,
        config.TEST_IMG_DIR, 
        config.XML_2007_TEST_DIR, 
        config.TEST_LABEL_DIR, 
        config.CLASS_TO_IDX,
        '2007'
    )

    make_data_yaml(config)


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