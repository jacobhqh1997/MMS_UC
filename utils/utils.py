import argparse


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", required=True, help="Local segmentation configuration")
    return parser.parse_args()
