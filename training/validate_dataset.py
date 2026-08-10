"""
Training package dataset validation entry point module.
Delegates dataset validation execution to dataset/validate_dataset.py.
"""

from dataset.validate_dataset import main, validate_yolo_dataset, print_validation_report

if __name__ == "__main__":
    main()
