
from dataset import create_dataset
from config import Config
from ultralytics.utils import LOGGER
import yaml
import logging
from evaluate import evaluate
from train import train

LOGGER.setLevel(logging.ERROR)

def main():
    #create_dataset(Config)
    #train(Config)
    evaluate(Config)
    

if __name__ == "__main__":
    main()