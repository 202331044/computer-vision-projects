import os
import shutil
import tarfile
import xml.etree.ElementTree as ET
import yaml

def on_fit_epoch_end(trainer):
    """
    Print training and validation results after each epoch.
    """
    epoch = trainer.epoch + 1
    total_epochs = trainer.epochs

    if epoch > total_epochs:
        return
        
    metrics = trainer.metrics
    loss = trainer.tloss
    
    print("\n" + "-" * 60)
    print(f"Epoch [{epoch}/{total_epochs}] Results")
    print("-" * 60)

    # Training Loss
    print(f"Box Loss       : {loss['box_loss'].item():.4f}")
    print(f"Classification : {loss['cls_loss'].item():.4f}")
    print(f"DFL Loss       : {loss['dfl_loss'].item():.4f}")

    # Validation Metrics
    print(f"Precision      : {metrics.get('metrics/precision(B)', 0) * 100:.2f}%")
    print(f"Recall         : {metrics.get('metrics/recall(B)', 0) * 100:.2f}%")
    print(f"mAP50          : {metrics.get('metrics/mAP50(B)', 0) * 100:.2f}%")
    print(f"mAP50-95       : {metrics.get('metrics/mAP50-95(B)', 0) * 100:.2f}%")

    print("-" * 60)

def make_data_yaml(config):
    """
    Create a YOLO dataset configuration YAML file.

    Args:
        config: Configuration object containing dataset paths,
                class names, and the number of classes.

    Returns:
        dict: Dictionary containing YOLO dataset configuration.
    """
    data_config = {
        'path': str(config.DATA_DIR),
        'train':"images/train",
        'val':'images/val',
        'test':'images/test',
        'nc':config.NUM_CLASSES,
        'names': config.CLASS_NAMES
    }

    config.DATA_YAML.parent.mkdir(
        parents=True, 
        exist_ok=True
    )

    with open(config.DATA_YAML, 'w', encoding='utf-8') as f:
        yaml.dump(
            data_config, 
            f, 
            sort_keys=False, 
            allow_unicode=True
        )
    
    return data_config

def get_xml_files(xml_dir):
    """
    Retrieve all XML annotation filenames from a directory.

    Args:
        xml_dir (str or Path): Directory containing XML annotation files.

    Returns:
        list: List of XML filenames.
    """
    files = []
    for file in os.listdir(xml_dir):
        if not file.endswith(".xml"):
            continue

        files.append(file)
    
    return files

def extract_voc_dataset(src, local_tar, extract_path):
    """
    Copy and extract a PASCAL VOC dataset archive.

    Args:
        src (str or Path): Source path of the dataset archive.
        local_tar (str or Path): Local path to save the copied archive.
        extract_path (str or Path): Directory to extract the archive into.

    Returns:
        None
    """
    shutil.copy2(src, local_tar)

    os.makedirs(extract_path, exist_ok=True)

    with tarfile.open(local_tar, 'r') as tar:
        tar.extractall(path=extract_path, filter='data')

def pascal_to_yolo(xml_path, label_path, class_to_idx):
    """
    Convert PASCAL VOC XML annotations into YOLO format.

    Bounding Box coordinates are converted from absolute pixel
    coordinates (xmin, ymin, xmax, ymax) to normalized
    coordinates (x_center, y_center, width, height).

    Args:
        xml_path (str or Path): Path to the PASCAL VOC XML file.
        label_path (str or Path): Path to save the YOLO TXT annotation.
        class_to_idx (dict): Dictionary mapping class names to class IDs.

    Returns:
        list: YOLO-formatted annotations for each valid object.
    """

    tree = ET.parse(xml_path)
    root = tree.getroot()

    size = root.find('size')
    img_width = int(size.find('width').text)
    img_height = int(size.find('height').text)

    annotations = []

    for obj in root.findall('object'):
        class_name = obj.find('name').text

        if class_name not in class_to_idx:
            continue

        class_id = class_to_idx[class_name]

        bbox = obj.find('bndbox')

        xmin = float(bbox.find('xmin').text)
        ymin = float(bbox.find('ymin').text)
        xmax = float(bbox.find('xmax').text)
        ymax = float(bbox.find('ymax').text)

        x_center = (xmin + xmax) / 2
        y_center = (ymin + ymax) / 2

        width = xmax - xmin
        height = ymax - ymin

        x_center /= img_width
        y_center /= img_height
        width /= img_width
        height /= img_height

        annotations.append(
            f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"
        )


    with open(label_path, "w", encoding="utf-8") as f:
        f.write("\n".join(annotations))
    
    return annotations

def pascal_folder_to_yolo(xml_dir, label_dir, class_to_idx):
    """
    Convert all PASCAL VOC XML annotations in a directory
    into YOLO TXT format.

    Args:
        xml_dir (str or Path): Directory containing XML annotation files.
        label_dir (str or Path): Directory to save YOLO TXT files.
        class_to_idx (dict): Dictionary mapping class names to class IDs.

    Returns:
        None
    """

    os.makedirs(label_dir, exist_ok=True)

    for filename in os.listdir(xml_dir):
        if not filename.endswith('.xml'):
            continue
        
        xml_path = os.path.join(xml_dir, filename)

        txt_filename = os.path.splitext(filename)[0] + ".txt"
        label_path = os.path.join(label_dir, txt_filename)

        pascal_to_yolo(xml_path, label_path, class_to_idx)