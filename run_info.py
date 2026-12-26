"""Labels of the training summary file that the training scripts write into the folder of every run.

    Training categories: cable, capsule, ...
    Test categories: bottle
    Status: success

Runs made with the original Chinese version of the training scripts carry the first two labels in Chinese; their summary
files are read as well. The two labels are written as unicode escapes below, so that the sources of this repository stay in
English.
"""
TRAIN = 'Training categories'
TEST = 'Test categories'
TRAIN_LEGACY = '\u8bad\u7ec3\u7c7b\u522b'      # the training label of the original Chinese version
TEST_LEGACY = '\u6d4b\u8bd5\u7c7b\u522b'      # the test label of the original Chinese version


def is_train(line):
    return TRAIN in line or TRAIN_LEGACY in line


def is_test(line):
    return TEST in line or TEST_LEGACY in line
