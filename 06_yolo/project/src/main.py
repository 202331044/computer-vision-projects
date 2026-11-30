from ultralytics import YOLO
from dataset import create_yolo_dataset
from utils import extract_voc_dataset, get_xml_files
from sklearn.model_selection import train_test_split
from config import Config
from ultralytics.utils import LOGGER
import yaml
import logging

LOGGER.setLevel(logging.ERROR)


tar_filenames = ['VOCtrainval_06-Nov-2007.tar', 'VOCtrainval_11-May-2012.tar']

for tar_filename in tar_filenames:
    src = Config.BASE_DIR / "data" / tar_filename
    local_tar = f'/content/{tar_filename}'
    extract_path = '/content/dataset'

    extract_voc_dataset(src, local_tar, extract_path)

tar_filename = 'VOCtest_06-Nov-2007.tar'
src = Config.BASE_DIR / "data" / tar_filename
local_tar = f'/content/{tar_filename}'
extract_path = '/content/dataset/test'
    
extract_voc_dataset(src, local_tar, extract_path)

files_2007 = get_xml_files(Config.XML_2007_DIR)
files_2012 = get_xml_files(Config.XML_2012_DIR)
test_2007 = get_xml_files(Config.XML_2007_TEST_DIR)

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
    Config.IMG_2007_DIR,
    Config.TRAIN_IMG_DIR, 
    Config.XML_2007_DIR, 
    Config.TRAIN_LABEL_DIR, 
    Config.CLASS_TO_IDX,
    '2007'
)

create_yolo_dataset(
    val_2007, 
    Config.IMG_2007_DIR,
    Config.VAL_IMG_DIR, 
    Config.XML_2007_DIR, 
    Config.VAL_LABEL_DIR, 
    Config.CLASS_TO_IDX,
    '2007'
)


create_yolo_dataset(
    train_2012, 
    Config.IMG_2012_DIR,
    Config.TRAIN_IMG_DIR, 
    Config.XML_2012_DIR, 
    Config.TRAIN_LABEL_DIR, 
    Config.CLASS_TO_IDX,
    '2012'
)

create_yolo_dataset(
    val_2012, 
    Config.IMG_2012_DIR,
    Config.VAL_IMG_DIR, 
    Config.XML_2012_DIR, 
    Config.VAL_LABEL_DIR, 
    Config.CLASS_TO_IDX,
    '2012'
)

create_yolo_dataset(
    test_2007, 
    Config.IMG_2007_TEST_DIR,
    Config.TEST_IMG_DIR, 
    Config.XML_2007_TEST_DIR, 
    Config.TEST_LABEL_DIR, 
    Config.CLASS_TO_IDX,
    '2007'
)

# model = YOLO('yolo11n.pt')
# model.train(
#     data=str(Config.DATA_YAML),
#     epochs=10,
#     batch=32
# )

best_model = YOLO('runs/detect/train/weights/best.pt')

metrics = best_model.val(
    data=str(Config.DATA_YAML),
    split='test',
    imgsz=640,
    batch=32
)

print(f"mAP50: {metrics.box.map50 * 100 :.2f}%")
print(f"mAP50-95: {metrics.box.map * 100 :.2f}%")
print(f"Precision: {metrics.box.mp * 100 :.2f}%")
print(f"Recall: {metrics.box.mr * 100 :.2f}%")